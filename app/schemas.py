from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LineItem(StrictModel):
    description: str = Field(min_length=1, max_length=1000)
    quantity: Decimal = Field(gt=0, allow_inf_nan=False)
    unit_price: Decimal = Field(ge=0, allow_inf_nan=False)
    amount: Decimal = Field(ge=0, allow_inf_nan=False)


class InvoiceData(StrictModel):
    vendor: str = Field(min_length=1, max_length=300)
    invoice_number: str = Field(min_length=1, max_length=150)
    line_items: list[LineItem] = Field(min_length=1, max_length=500)
    subtotal: Decimal = Field(ge=0, allow_inf_nan=False)
    tax: Decimal = Field(ge=0, allow_inf_nan=False)
    total: Decimal = Field(ge=0, allow_inf_nan=False)
    currency: str = Field(pattern=r"^[A-Z]{3}$")


class Comparison(StrictModel):
    discrepancies: list[str] = Field(max_length=100)
    evidence_ids: list[str] = Field(max_length=30)
    uncertain: bool


class ApprovalRequest(StrictModel):
    decision: Literal["approved", "rejected"]
    notes: str = Field(min_length=1, max_length=4000)


class AuditResult(BaseModel):
    id: str
    document_name: str
    status: Literal["PROCESSING", "PENDING_APPROVAL", "APPROVED", "REJECTED", "FAILED"]
    invoice: dict | None
    discrepancies: list[str]
    contract_citations: list[dict]
    requires_human_review: bool
    reviewer_at: str | None
    reviewer_notes: str | None
    created_at: str
    trace: list[dict]
