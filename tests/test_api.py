"""HTTP integration on one async loop, without running the production lifespan."""

import asyncio
import hashlib
import io
import zipfile
from uuid import UUID

import httpx
import pytest
from qdrant_client import QdrantClient

from app import main
from app.graph.workflow import build_workflow
from app.services.db import checkpointer
from app.services.parser import Parser
from app.services.rag import Rag
from test_workflow import (OTHER_TOKEN, REVIEWER_TOKEN, UPLOADER_TOKEN, FakeModel,
                           FakeParser, FakeRag, db, make_invoice, settings)

PDF = b"%PDF-1.7\nTest parser boundary fixture"


def headers(token=REVIEWER_TOKEN):
    return {"X-API-Key": token}


def docx_bytes(relationship=None):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", '<document xmlns="urn:test"><body/></document>')
        if relationship is not None:
            archive.writestr("word/_rels/document.xml.rels", relationship)
    return buffer.getvalue()


@pytest.fixture
async def api(settings, db, monkeypatch):
    parser, rag, model = FakeParser(), FakeRag(), FakeModel(make_invoice("6000"))
    async with checkpointer(settings) as saver:
        graph = build_workflow(parser, rag, model, db, saver)
        for key, value in {"settings": settings, "db": db, "parser": parser, "rag": rag,
                           "graph": graph, "capacity": asyncio.Semaphore(2)}.items():
            monkeypatch.setattr(main.app.state, key, value, raising=False)
        # ASGITransport intentionally does not run lifespan, and keeps saver/DB on this loop.
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),
                                     base_url="http://test") as client:
            yield client, parser, rag, model


async def submit(client, token=UPLOADER_TOKEN, name="invoice.pdf", content=PDF):
    response = await client.post("/api/audits", headers=headers(token),
                                 files={"file": (name, content, "application/octet-stream")})
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "PENDING_APPROVAL", response.text
    return response.json()


async def test_authentication_roles_and_security_headers(api):
    client, _, _, _ = api
    for supplied in [{}, headers("invalid")]:
        assert (await client.get("/api/me", headers=supplied)).status_code == 401
    response = await client.get("/api/me", headers=headers(UPLOADER_TOKEN))
    assert response.json() == {"tenant_id": "tenant-a", "role": "uploader"}
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
    audit = await submit(client)
    for method, path, kwargs in [
        ("GET", "/api/audits", {}),
        ("POST", f"/api/audits/{audit['id']}/retry", {}),
        ("POST", f"/api/audits/{audit['id']}/approval", {"json": {"decision": "approved", "notes": "Reviewed"}}),
    ]:
        assert (await client.request(method, path, headers=headers(UPLOADER_TOKEN), **kwargs)).status_code == 403


async def test_tenant_isolation_for_get_list_approval_and_retry(api):
    client, _, rag, _ = api
    audit = await submit(client)
    assert rag.queries[0][0] == "tenant-a"
    for method, suffix, kwargs in [
        ("GET", "", {}), ("POST", "/retry", {}),
        ("POST", "/approval", {"json": {"decision": "approved", "notes": "Foreign reviewer"}}),
    ]:
        response = await client.request(method, f"/api/audits/{audit['id']}{suffix}",
                                        headers=headers(OTHER_TOKEN), **kwargs)
        assert response.status_code == 404
    assert (await client.get("/api/audits", headers=headers(OTHER_TOKEN))).json() == []
    assert [item["id"] for item in (await client.get("/api/audits?pending=true", headers=headers())).json()] == [audit["id"]]
    assert (await client.get("/api/audits/not-a-uuid", headers=headers())).status_code == 404
    assert (await client.get(f"/api/audits/{audit['id']}", headers=headers(UPLOADER_TOKEN))).json() == audit


@pytest.mark.parametrize("name", ["../../outside.pdf", "..\\..\\outside.pdf", "C:\\private\\outside.pdf"])
async def test_upload_traversal_is_sanitized_and_audit_path_stays_inside_upload_root(api, settings, name):
    client, parser, _, _ = api
    result = await submit(client, name=name)
    assert result["document_name"] == "outside.pdf"
    path = parser.paths[-1]
    assert path.name == "document.pdf"
    assert path.parent.parent.resolve() == settings.upload_dir.resolve()
    UUID(path.parent.name)
    assert path.read_bytes() == PDF  # Accepted invoices are retained for recovery.


@pytest.mark.parametrize("name,content,status", [
    ("bad.pdf", b"not a PDF", 400), ("bad.png", b"not a PNG", 400),
    ("bad.jpg", b"not a JPEG", 400), ("bad.docx", b"not a zip", 400),
    ("missing.docx", b"PK", 400), ("invoice.exe", PDF, 415), ("empty.pdf", b"", 400),
])
async def test_invalid_uploads_are_rejected_before_parsing_and_cleaned(api, settings, name, content, status):
    client, parser, _, _ = api
    response = await client.post("/api/audits", headers=headers(), files={"file": (name, content)})
    assert response.status_code == status
    assert parser.paths == []
    assert list(settings.upload_dir.iterdir()) == []
    assert (await client.get("/api/audits", headers=headers())).json() == []


@pytest.mark.parametrize("name,content", [("image.png", b"\x89PNG\r\n\x1a\nfixture"),
                                         ("image.jpg", b"\xff\xd8\xfffixture"),
                                         ("contract.docx", docx_bytes())])
async def test_allowed_signatures_reach_parser_and_contract_uploads_are_cleaned(api, settings, name, content):
    client, parser, rag, _ = api
    response = await client.post("/api/contracts", headers=headers(UPLOADER_TOKEN),
                                 files={"file": (name, content)})
    assert response.status_code == 200, response.text
    assert response.json() == {"document_name": name, "chunks": 1}
    assert rag.indexed[0][0] == "tenant-a"
    assert rag.indexed[0][1] == name
    UUID(rag.indexed[0][3])
    assert len(parser.paths) == 1
    assert not parser.paths[0].exists()
    assert list(settings.upload_dir.iterdir()) == []


@pytest.mark.parametrize("size,status", [(main.MAX_UPLOAD, 200), (main.MAX_UPLOAD + 1, 413)])
async def test_fifteen_megabyte_boundary(api, settings, size, status):
    client, parser, _, _ = api
    content = PDF + b"x" * (size - len(PDF))
    response = await client.post("/api/contracts", headers=headers(), files={"file": ("large.pdf", content)})
    assert response.status_code == status, response.text
    assert len(parser.paths) == (1 if status == 200 else 0)
    assert list(settings.upload_dir.iterdir()) == []


@pytest.mark.parametrize("quote", ['"', "'"])
async def test_docx_external_relationships_rejected_at_upload(api, settings, quote):
    client, parser, _, _ = api
    xml = (f'<Relationships><Relationship TargetMode={quote}External{quote} '
           'Target="http://169.254.169.254/latest/meta-data/"/></Relationships>')
    response = await client.post("/api/audits", headers=headers(),
                                 files={"file": ("ssrf.docx", docx_bytes(xml))})
    assert response.status_code == 400
    assert parser.paths == []
    assert list(settings.upload_dir.iterdir()) == []


@pytest.mark.parametrize("xml", [
    b'<Relationships><Relationship TargetMode = "External" Target="http://127.0.0.1/"/></Relationships>',
    '<Relationships><Relationship TargetMode="External" Target="http://127.0.0.1/"/></Relationships>'.encode("utf-16"),
    b'<!DOCTYPE Relationships [<!ENTITY x "External">]><Relationships/>',
])
async def test_real_parser_docx_xml_guard_runs_before_converter_or_downloads(settings, tmp_path, xml):
    path = tmp_path / "ssrf.docx"
    path.write_bytes(docx_bytes(xml))
    parser = Parser(settings)
    with pytest.raises(ValueError, match="External DOCX|declarations forbidden"):
        await parser.parse(path)
    assert parser._converter is None


@pytest.mark.parametrize("xml", [
    '<Relationships><Relationship TargetMode = "eXtErNaL" Target="http://127.0.0.1/"/></Relationships>',
    '<Relationships><Relationship TargetMode="External" Target="http://127.0.0.1/"/></Relationships>'.encode("utf-16"),
    '<Relationships><Relationship TargetMode="Ext&#101;rnal" Target="http://127.0.0.1/"/></Relationships>',
    '<!DOCTYPE Relationships [<!ENTITY x "External">]><Relationships/>',
    '<Relationships>',
])
async def test_upload_guard_rejects_external_or_unsafe_relationship_xml(api, settings, xml):
    client, parser, _, _ = api
    response = await client.post("/api/audits", headers=headers(),
                                 files={"file": ("ssrf.docx", docx_bytes(xml))})
    assert response.status_code == 400
    assert not parser.paths
    assert list(settings.upload_dir.iterdir()) == []


@pytest.mark.parametrize("payload", [{"decision": "approved"}, {"decision": "approved", "notes": ""},
                                     {"decision": "approved", "notes": "x" * 4001},
                                     {"decision": "approved", "notes": "Reviewed", "reviewer_id": "spoof"}])
async def test_approval_validation_leaves_real_interrupt_pending(api, payload):
    client, _, _, _ = api
    audit = await submit(client)
    response = await client.post(f"/api/audits/{audit['id']}/approval", headers=headers(), json=payload)
    assert response.status_code == 422
    result = (await client.get(f"/api/audits/{audit['id']}", headers=headers())).json()
    assert result["status"] == "PENDING_APPROVAL"
    assert result["reviewer_notes"] is None


async def test_real_graph_approval_notes_attribution_and_double_approval_conflict(api):
    client, parser, rag, model = api
    audit = await submit(client)
    path = f"/api/audits/{audit['id']}/approval"
    payload = {"decision": "approved", "notes": "Reviewed contract and approved the threshold override."}
    response = await client.post(path, headers=headers(), json=payload)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["status"] == "APPROVED"
    assert result["reviewer_notes"] == payload["notes"]
    assert result["reviewer_at"]
    human = next(item for item in result["trace"] if item["node"] == "human_approval")
    assert human["reviewer"] == hashlib.sha256(REVIEWER_TOKEN.encode()).hexdigest()[:16]
    assert REVIEWER_TOKEN not in response.text
    assert (await client.post(path, headers=headers(), json={"decision": "rejected", "notes": "Second"})).status_code == 409
    assert (await client.post(f"/api/audits/{audit['id']}/retry", headers=headers())).status_code == 409
    assert (await client.get(f"/api/audits/{audit['id']}", headers=headers())).json() == result
    assert len(parser.paths) == len(rag.queries) == 1
    assert len(model.calls) == 2


async def test_concurrent_approval_refused_under_real_database_lease(api, db):
    client, _, _, _ = api
    audit = await submit(client)
    path = f"/api/audits/{audit['id']}/approval"
    payload = {"decision": "approved", "notes": "Reviewed"}
    # Hold a real lease to make overlap deterministic instead of relying on timing.
    async with db.lease("tenant-a", audit["id"]):
        responses = await asyncio.gather(*(client.post(path, headers=headers(), json=payload) for _ in range(2)))
        assert [response.status_code for response in responses] == [409, 409]
    responses = await asyncio.gather(*(client.post(path, headers=headers(), json=payload) for _ in range(2)))
    assert sorted(response.status_code for response in responses) == [200, 409]
    final = (await client.get(f"/api/audits/{audit['id']}", headers=headers())).json()
    assert final["status"] == "APPROVED"
    assert sum(item["node"] == "human_approval" for item in final["trace"]) == 1
    assert sum(item["node"] == "finalize" for item in final["trace"]) == 1


async def test_retry_pending_does_not_resume_without_a_decision(api):
    client, parser, _, model = api
    audit = await submit(client)
    response = await client.post(f"/api/audits/{audit['id']}/retry", headers=headers())
    assert response.status_code == 200
    assert response.json() == audit
    assert len(parser.paths) == 1
    assert len(model.calls) == 2


async def test_readiness_with_real_healthy_database_and_embedded_qdrant(api, settings, monkeypatch):
    client, _, _, _ = api
    rag = Rag(settings)
    rag._client = QdrantClient(location=":memory:")
    monkeypatch.setattr(main.app.state, "rag", rag)
    try:
        assert (await client.get("/health/live")).json() == {"status": "live"}
        response = await client.get("/health/ready")
        assert response.status_code == 200, response.text
        assert response.json() == {"status": "ready", "model_providers_probed": False}
    finally:
        await rag.close()
