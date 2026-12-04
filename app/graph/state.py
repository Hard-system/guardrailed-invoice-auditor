from typing import TypedDict


class AuditState(TypedDict, total=False):
    audit_id: str
    tenant_id: str
    document_name: str
    upload_path: str
    markdown: str
    parsed_document: dict
    invoice: dict
    math_error: bool
    discrepancies: list[str]
    contract_citations: list[dict]
    requires_human_review: bool
    decision: str
    reviewer_notes: str
    reviewer_at: str
    trace: list[dict]
