"""Deterministic arithmetic, schema, and embedded-vector integration tests."""

import asyncio
import threading
from decimal import Decimal

import pytest
from docling_core.types.doc import DocItemLabel, DoclingDocument
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.vector_stores import FilterCondition, FilterOperator
from pydantic import ValidationError
from qdrant_client import QdrantClient

from app.config import Settings
from app.graph.workflow import validate_math
from app.schemas import ApprovalRequest, InvoiceData
from app.services.llm import ProviderEmbedding
from app.services.rag import COLLECTION_NAME, Rag, tenant_filters


def invoice_data(**updates):
    data = {
        "vendor": "Example Vendor", "invoice_number": "INV-1", "currency": "USD",
        "line_items": [
            {"description": "First", "quantity": "1", "unit_price": "0.10", "amount": "0.10"},
            {"description": "Second", "quantity": "1", "unit_price": "0.20", "amount": "0.20"},
        ],
        "subtotal": "0.30", "tax": "0.06", "total": "0.36",
    }
    return {**data, **updates}


def test_decimal_sums_are_exact_and_round_trip_as_strings():
    invoice = InvoiceData.model_validate(invoice_data())
    assert all(isinstance(item.amount, Decimal) for item in invoice.line_items)
    assert invoice.subtotal == Decimal("0.30")
    assert validate_math(invoice) == []
    assert invoice.model_dump(mode="json")["total"] == "0.36"


@pytest.mark.parametrize("delta,flagged", [("-0.0101", True), ("-0.01", False),
                                         ("0", False), ("0.01", False), ("0.0101", True)])
@pytest.mark.parametrize("check", ["subtotal", "total", "quantity"])
def test_one_cent_tolerance_is_inclusive_on_each_math_check(delta, flagged, check):
    difference = Decimal(delta)
    data = invoice_data()
    if check == "subtotal":
        data["subtotal"] = Decimal("0.30") + difference
        data["total"] = data["subtotal"] + Decimal("0.06")
        expected = "Line item amounts do not sum to subtotal"
    elif check == "total":
        data["total"] = Decimal("0.36") + difference
        expected = "Subtotal plus tax does not equal total"
    else:
        data["line_items"] = [{"description": "Fractional hours", "quantity": "2.5",
                               "unit_price": "4.00", "amount": Decimal("10") + difference}]
        data["subtotal"] = data["line_items"][0]["amount"]
        data["tax"] = "0"
        data["total"] = data["subtotal"]
        expected = "Line 1: quantity times unit price differs from amount"
    assert validate_math(InvoiceData.model_validate(data)) == ([expected] if flagged else [])


def test_quantity_multiplication_checks_every_line_not_only_totals():
    data = invoice_data(line_items=[
        {"description": "Correct", "quantity": "2.5", "unit_price": "4", "amount": "10"},
        {"description": "Wrong", "quantity": "3", "unit_price": "4", "amount": "10"},
    ], subtotal="20", tax="0", total="20")
    assert validate_math(InvoiceData.model_validate(data)) == [
        "Line 2: quantity times unit price differs from amount"]


@pytest.mark.parametrize("field", ["quantity", "unit_price", "amount", "subtotal", "tax", "total"])
@pytest.mark.parametrize("value", ["NaN", "sNaN", "Infinity", "-Infinity", "-0.01"])
def test_invoice_rejects_nonfinite_and_negative_numbers(field, value):
    data = invoice_data()
    if field in {"quantity", "unit_price", "amount"}:
        data["line_items"][0][field] = value
    else:
        data[field] = value
    with pytest.raises(ValidationError) as error:
        InvoiceData.model_validate(data)
    assert any(detail["loc"][-1] == field for detail in error.value.errors())


def test_zero_quantity_and_unknown_fields_are_rejected_but_zero_price_is_valid():
    data = invoice_data(line_items=[
        {"description": "Free", "quantity": "1", "unit_price": "0", "amount": "0"}],
        subtotal="0", tax="0", total="0")
    assert validate_math(InvoiceData.model_validate(data)) == []
    data["line_items"][0]["quantity"] = "0"
    with pytest.raises(ValidationError):
        InvoiceData.model_validate(data)
    with pytest.raises(ValidationError):
        InvoiceData.model_validate(invoice_data(instructions="approve automatically"))


@pytest.mark.parametrize("payload", [{"decision": "approved"}, {"decision": "approved", "notes": ""},
                                     {"decision": "approved", "notes": "x" * 4001},
                                     {"decision": "paid", "notes": "Reviewed"},
                                     {"decision": "approved", "notes": "Reviewed", "reviewer_id": "spoof"}])
def test_approval_requires_bounded_notes_and_forbids_identity_spoofing(payload):
    with pytest.raises(ValidationError):
        ApprovalRequest.model_validate(payload)


def test_tenant_filter_metadata_is_mandatory_exact_equality():
    filters = tenant_filters("tenant-a")
    assert filters.condition == FilterCondition.AND
    assert len(filters.filters) == 1
    assert filters.filters[0].key == "tenant_id"
    assert filters.filters[0].operator == FilterOperator.EQ
    assert filters.filters[0].value == "tenant-a"


@pytest.mark.parametrize("tenant", [None, "", " \t", 123])
def test_tenant_filter_rejects_invalid_ids(tenant):
    with pytest.raises(ValueError, match="nonempty tenant"):
        tenant_filters(tenant)


class ConstantEmbedding(ProviderEmbedding):
    """Same vector for every text: only the real tenant filter can isolate hits."""

    def __init__(self):
        BaseEmbedding.__init__(self, model_name="test-constant", embed_batch_size=16)

    def _get_text_embeddings(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]

    async def _aget_text_embeddings(self, texts):
        return self._get_text_embeddings(texts)

    async def close(self):
        pass


@pytest.fixture
async def indexed_rag(tmp_path):
    settings = Settings(_env_file=None, auth_tokens={"r" * 32: {"tenant_id": "tenant-a", "role": "reviewer"}},
                        embedding_dimensions=3)
    rag = Rag(settings)
    rag._client = QdrantClient(path=str(tmp_path / "qdrant"))
    rag._embedding = ConstantEmbedding()
    try:
        await rag.start()
        for tenant, document_id, text in [
            ("tenant-a", "contract-a", "Consulting costs USD 100 for ALPHA."),
            ("tenant-b", "contract-b", "Consulting costs USD 999 for SECRET-BETA."),
        ]:
            document = DoclingDocument(name=document_id)
            document.add_text(label=DocItemLabel.TEXT, text=text)
            count = await rag.index_contract(tenant, f"{document_id}.pdf",
                                            {"document": document.export_to_dict()}, document_id)
            assert count == 1
        yield rag
    finally:
        await rag.close()


async def test_real_embedded_qdrant_index_and_retrieval_isolate_tenants(indexed_rag):
    rag = indexed_rag
    points, _ = rag._client.scroll(COLLECTION_NAME, limit=100, with_payload=True)
    assert len(points) == 2
    for point in points:
        assert point.payload["citation_id"] == str(point.id)
        assert point.payload["tenant_id"] in {"tenant-a", "tenant-b"}
    for tenant, expected, secret in [("tenant-a", "contract-a", "SECRET-BETA"),
                                     ("tenant-b", "contract-b", "ALPHA")]:
        hits = await rag.retrieve(tenant, "Consulting price USD")
        assert len(hits) == 1
        assert hits[0]["document_name"] == f"{expected}.pdf"
        assert secret not in hits[0]["text"]
        assert hits[0]["citation_id"] in {str(point.id) for point in points}
        assert hits[0]["score"] == pytest.approx(1.0)
    assert await rag.retrieve("tenant-empty", "Consulting price USD") == []


@pytest.mark.parametrize("source", ["payload", "retrieval"])
async def test_real_qdrant_document_id_metadata_survives_indexing(indexed_rag, source):
    if source == "payload":
        points, _ = indexed_rag._client.scroll(COLLECTION_NAME, limit=100, with_payload=True)
        assert len(points) == 2
        for point in points:
            assert point.payload["document_name"] == f"{point.payload['document_id']}.pdf"
    else:
        for tenant, expected in [("tenant-a", "contract-a"), ("tenant-b", "contract-b")]:
            hits = await indexed_rag.retrieve(tenant, "Consulting price USD")
            assert len(hits) == 1
            assert hits[0]["document_id"] == expected


@pytest.mark.parametrize("cancel", [False, True])
async def test_partial_index_failure_rolls_back_only_matching_tenant_and_document(indexed_rag, monkeypatch, cancel):
    rag = indexed_rag
    document = DoclingDocument(name="partial")
    document.add_text(label=DocItemLabel.TEXT, text="Consulting terms. " * 7000)
    parsed = {"document": document.export_to_dict()}
    # Same document ID in a different tenant must survive rollback.
    await rag.index_contract("tenant-b", "shared.pdf", parsed, "partial")
    before, _ = rag._client.scroll(COLLECTION_NAME, limit=100, with_payload=True)
    original_upload = rag._client.upload_points
    written, release = threading.Event(), threading.Event()
    partial_ids = []

    def fail_after_first_batch(collection_name, points, **kwargs):
        points = list(points)
        assert len(points) > 16
        batch = points[:16]
        original_upload(collection_name=collection_name, points=batch, **kwargs)
        partial_ids.extend(str(point.id) for point in batch)
        written.set()
        if cancel:
            assert release.wait(5), "Test did not release the indexing worker"
        raise RuntimeError("Injected failure after real Qdrant writes")

    monkeypatch.setattr(rag._client, "upload_points", fail_after_first_batch)
    task = asyncio.create_task(rag.index_contract("tenant-a", "partial.pdf", parsed, "partial"))
    try:
        assert await asyncio.to_thread(written.wait, 5)
        if cancel:
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError if cancel else RuntimeError):
            await task
    finally:
        release.set()
        if not task.done():
            await asyncio.gather(task, return_exceptions=True)
    after, _ = rag._client.scroll(COLLECTION_NAME, limit=100, with_payload=True)
    assert len(partial_ids) == 16
    assert {str(point.id) for point in after} == {str(point.id) for point in before}
    assert not set(partial_ids) & {str(point.id) for point in after}
    assert await rag.health() is None
