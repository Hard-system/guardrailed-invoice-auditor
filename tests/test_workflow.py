"""Real SQLite and LangGraph tests; only external-service boundaries are fake."""

import asyncio
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import pytest
from langgraph.types import Command

from app.config import Settings
from app.graph.workflow import build_workflow
from app.schemas import Comparison, InvoiceData
from app.services.db import Database, checkpointer

REVIEWER_TOKEN = "reviewer-test-" + "a" * 32
UPLOADER_TOKEN = "uploader-test-" + "b" * 32
OTHER_TOKEN = "other-test-" + "c" * 32
CITATION = {"citation_id": "clause-1", "document_id": "contract-1",
            "document_name": "contract.pdf", "text": "Example Vendor pricing in USD", "score": 1.0}


def make_invoice(total="100"):
    return InvoiceData.model_validate({
        "vendor": "Example Vendor", "invoice_number": "INV-1", "currency": "USD",
        "line_items": [{"description": "Consulting", "quantity": "1", "unit_price": total, "amount": total}],
        "subtotal": total, "tax": "0", "total": total,
    })


class FakeParser:
    def __init__(self):
        self.paths = []

    async def parse(self, path):
        assert isinstance(path, Path)
        assert path.is_file()
        self.paths.append(path)
        return {"markdown": "Untrusted invoice text", "document": {"name": "test-document"}}


class FakeModel:
    def __init__(self, invoice=None, comparison=None):
        self.invoice = invoice if invoice is not None else make_invoice()
        self.comparison = comparison if comparison is not None else Comparison(
            discrepancies=[], evidence_ids=["clause-1"], uncertain=False)
        self.calls = []

    async def structured(self, schema, system, content):
        self.calls.append((schema, system, content))
        if schema is InvoiceData:
            return self.invoice.model_copy(deep=True)
        assert schema is Comparison
        return self.comparison.model_copy(deep=True)


class FakeRag:
    def __init__(self, citations=None):
        self.citations = [dict(CITATION)] if citations is None else citations
        self.queries = []
        self.indexed = []

    async def retrieve(self, tenant_id, query):
        self.queries.append((tenant_id, query))
        return [dict(citation) for citation in self.citations]

    async def index_contract(self, tenant_id, name, parsed, document_id):
        self.indexed.append((tenant_id, name, parsed, document_id))
        return 1


@pytest.fixture
def settings(tmp_path):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    return Settings(_env_file=None,
                    database_url=f"sqlite+aiosqlite:///{(tmp_path / 'audit.db').as_posix()}",
                    checkpoint_url=f"sqlite:///{(tmp_path / 'checkpoints.db').as_posix()}",
                    upload_dir=uploads, embedding_dimensions=3, allow_model_downloads=False,
                    auth_tokens={
                        REVIEWER_TOKEN: {"tenant_id": "tenant-a", "role": "reviewer"},
                        UPLOADER_TOKEN: {"tenant_id": "tenant-a", "role": "uploader"},
                        OTHER_TOKEN: {"tenant_id": "tenant-b", "role": "reviewer"},
                    })


@pytest.fixture
async def db(settings):
    database = Database(settings)
    await database.start()
    try:
        yield database
    finally:
        await database.close()


@pytest.fixture
def initial(tmp_path):
    path = tmp_path / "invoice.pdf"
    path.write_bytes(b"%PDF-1.7\nTest boundary fixture")
    return {"audit_id": str(uuid4()), "tenant_id": "tenant-a", "document_name": "invoice.pdf",
            "upload_path": str(path), "trace": []}


def thread_config(initial):
    return {"configurable": {"thread_id": f"{initial['tenant_id']}:{initial['audit_id']}"}}


async def test_real_sqlite_get_list_save_and_leases_are_tenant_scoped(db):
    await db.create("tenant-a", "audit-a", "a.pdf")
    await db.create("tenant-b", "audit-b", "b.pdf")
    await db.save({"audit_id": "audit-a", "tenant_id": "tenant-a", "requires_human_review": True},
                  "PENDING_APPROVAL")
    await db.save({"audit_id": "audit-a", "tenant_id": "tenant-b", "reviewer_notes": "attack"}, "REJECTED")
    assert await db.get("tenant-b", "audit-a") is None
    result = await db.get("tenant-a", "audit-a")
    assert result.status == "PENDING_APPROVAL"
    assert result.requires_human_review is True
    assert result.reviewer_notes is None
    assert [item.id for item in await db.list("tenant-a", False)] == ["audit-a"]
    assert [item.id for item in await db.list("tenant-a", True)] == ["audit-a"]
    assert [item.id for item in await db.list("tenant-b", False)] == ["audit-b"]
    assert await db.list("tenant-b", True) == []
    with pytest.raises(RuntimeError, match="already being processed"):
        async with db.lease("tenant-b", "audit-a"):
            pytest.fail("A foreign tenant acquired the lease")


async def test_lease_concurrent_refusal_across_database_connections_and_release(db, settings):
    peer = Database(settings)
    entered, release = asyncio.Event(), asyncio.Event()
    await db.create("tenant-a", "leased", "invoice.pdf")

    async def holder():
        async with db.lease("tenant-a", "leased"):
            entered.set()
            await release.wait()

    task = asyncio.create_task(holder())
    try:
        await asyncio.wait_for(entered.wait(), 5)
        with pytest.raises(RuntimeError, match="already being processed"):
            async with peer.lease("tenant-a", "leased"):
                pytest.fail("Concurrent lease was granted")
    finally:
        release.set()
        await task
        await peer.close()
    async with db.lease("tenant-a", "leased"):
        pass
    with pytest.raises(ValueError, match="test exception"):
        async with db.lease("tenant-a", "leased"):
            raise ValueError("test exception")
    async with db.lease("tenant-a", "leased"):
        pass


@pytest.mark.parametrize("total,citations,comparison,expected", [
    ("5000", [CITATION], Comparison(discrepancies=[], evidence_ids=["clause-1"], uncertain=False), False),
    ("5000.01", [CITATION], Comparison(discrepancies=[], evidence_ids=["clause-1"], uncertain=False), True),
    ("100", [], Comparison(discrepancies=[], evidence_ids=[], uncertain=False), True),
    ("100", [CITATION], Comparison(discrepancies=[], evidence_ids=[], uncertain=False), True),
    ("100", [CITATION], Comparison(discrepancies=[], evidence_ids=["invented"], uncertain=False), True),
    ("100", [CITATION], Comparison(discrepancies=[], evidence_ids=["clause-1"], uncertain=True), True),
    ("100", [CITATION], Comparison(discrepancies=["Wrong contract price"], evidence_ids=["clause-1"], uncertain=False), True),
])
async def test_real_graph_review_gates(db, settings, initial, total, citations, comparison, expected):
    parser, rag, model = FakeParser(), FakeRag(citations), FakeModel(make_invoice(total), comparison)
    await db.create(initial["tenant_id"], initial["audit_id"], initial["document_name"])
    async with checkpointer(settings) as saver:
        graph = build_workflow(parser, rag, model, db, saver)
        await graph.ainvoke(initial, thread_config(initial))
        snapshot = await graph.aget_state(thread_config(initial))
        assert snapshot.values["requires_human_review"] is expected
        assert bool(snapshot.interrupts) is expected
        assert snapshot.next == (("human_approval_node",) if expected else ())
        assert rag.queries[0][0] == "tenant-a"
        assert "Example Vendor" in rag.queries[0][1]
        assert len(model.calls) == (2 if citations else 1)
        if not citations:
            assert "No contract evidence retrieved; manual verification required" in snapshot.values["discrepancies"]
        if not expected:
            result = await db.get(initial["tenant_id"], initial["audit_id"])
            assert result.status == "APPROVED"
            assert result.reviewer_at is None
            assert result.reviewer_notes is None


@pytest.mark.parametrize("decision", ["approved", "rejected"])
async def test_interrupt_resume_final_db_and_new_compile_are_durable(db, settings, initial, decision):
    invoice = make_invoice()
    invoice.line_items[0].quantity = Decimal("2")
    parser, rag, model = FakeParser(), FakeRag(), FakeModel(invoice)
    cfg = thread_config(initial)
    await db.create(initial["tenant_id"], initial["audit_id"], initial["document_name"])
    async with checkpointer(settings) as saver:
        graph = build_workflow(parser, rag, model, db, saver)
        await graph.ainvoke(initial, cfg)
        pending = await graph.aget_state(cfg)
        assert pending.next == ("human_approval_node",)
        assert pending.interrupts[0].value["audit_id"] == initial["audit_id"]
        assert pending.values["math_error"] is True
        await db.save(pending.values, "PENDING_APPROVAL")
        assert (await db.get("tenant-a", initial["audit_id"])).status == "PENDING_APPROVAL"

    # Close the connection and reopen the on-disk saver before resuming.
    async with checkpointer(settings) as saver:
        graph = build_workflow(parser, rag, model, db, saver)
        assert (await graph.aget_state(cfg)).interrupts
        await graph.ainvoke(Command(resume={"decision": decision,
                            "notes": "Reviewed and explicitly accepted the printed math discrepancy.",
                            "reviewer_at": "2026-12-04T10:00:00+00:00", "reviewer_id": "reviewer-fingerprint"}), cfg)
        final = await graph.aget_state(cfg)
        assert final.next == ()
        assert final.interrupts == ()
        result = await db.get("tenant-a", initial["audit_id"])
        assert result.status == decision.upper()
        assert result.reviewer_notes == final.values["reviewer_notes"]
        assert result.reviewer_at == "2026-12-04T10:00:00+00:00"
        assert result.discrepancies == ["Line 1: quantity times unit price differs from amount"]
        assert result.requires_human_review is True
        assert result.invoice == invoice.model_dump(mode="json")
        assert result.trace == final.values["trace"]
        human = next(item for item in result.trace if item["node"] == "human_approval")
        assert human["reviewer"] == "reviewer-fingerprint"
        assert human["decision"] == decision

    async with checkpointer(settings) as saver:
        reloaded = build_workflow(parser, rag, model, db, saver)
        snapshot = await reloaded.aget_state(cfg)
        assert snapshot.values == final.values
        assert snapshot.next == ()
        assert not (await reloaded.aget_state({"configurable": {
            "thread_id": f"tenant-b:{initial['audit_id']}"}})).values
    peer = Database(settings)
    try:
        assert (await peer.get("tenant-a", initial["audit_id"])).model_dump() == result.model_dump()
    finally:
        await peer.close()
    assert len(parser.paths) == 1
    assert len(model.calls) == 2
    assert len(rag.queries) == 1
