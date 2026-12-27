"""Core Pydantic schemas for DocuFlow India extraction, validation, and PO matching."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

ABSTAIN_TOKEN = "ABSTAIN"


class ApprovalStatus(str, Enum):
    AUTO_APPROVED = "AUTO_APPROVED"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    EXTRACTION_FAILED = "EXTRACTION_FAILED"
    REVIEWED_APPROVED = "REVIEWED_APPROVED"
    REVIEWED_REJECTED = "REVIEWED_REJECTED"


class RuleOutcome(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    SKIPPED = "SKIPPED"


class PartyInfo(BaseModel):
    name: str | None = None
    gstin: str | None = None


class LineItemRaw(BaseModel):
    description: str = ""
    hsn_sac: str | None = None
    quantity: float | int | str | None = None
    unit_price: float | int | str | None = None
    taxable_value: float | int | str | None = None
    tax_rate_percent: float | int | str | None = None
    tax_amount: float | int | str | None = None


class InvoiceExtractionRaw(BaseModel):
    """Exact JSON schema requested from Patram 1.5."""

    invoice_number: str | None = None
    invoice_date: str | None = None
    supplier: PartyInfo = Field(default_factory=PartyInfo)
    buyer: PartyInfo = Field(default_factory=PartyInfo)
    po_number: str | None = None
    line_items: list[LineItemRaw] = Field(default_factory=list)
    subtotal: float | int | str | None = None
    cgst: float | int | str | None = None
    sgst: float | int | str | None = None
    igst: float | int | str | None = None
    total: float | int | str | None = None
    currency: str | None = None
    page_numbers_used: list[int] = Field(default_factory=list)


class LineItemNormalised(BaseModel):
    description: str = ""
    hsn_sac: str | None = None
    quantity: float | None = None
    unit_price: float | None = None
    taxable_value: float | None = None
    tax_rate_percent: float | None = None
    tax_amount: float | None = None
    abstained_fields: list[str] = Field(default_factory=list)


class InvoiceNormalised(BaseModel):
    invoice_number: str | None = None
    invoice_date: str | None = None  # ISO YYYY-MM-DD when parseable
    invoice_date_raw: str | None = None
    supplier_name: str | None = None
    supplier_gstin: str | None = None
    buyer_name: str | None = None
    buyer_gstin: str | None = None
    po_number: str | None = None
    line_items: list[LineItemNormalised] = Field(default_factory=list)
    subtotal: float | None = None
    cgst: float | None = None
    sgst: float | None = None
    igst: float | None = None
    total: float | None = None
    currency: str | None = None
    page_numbers_used: list[int] = Field(default_factory=list)
    abstained_fields: list[str] = Field(default_factory=list)
    parse_warnings: list[str] = Field(default_factory=list)
    audit_changes: dict[str, dict[str, Any]] = Field(default_factory=dict)


class RuleResult(BaseModel):
    rule_id: str  # R1..R13
    name: str
    outcome: RuleOutcome
    explanation: str
    expected: str | float | None = None
    actual: str | float | None = None
    difference: float | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class POMismatch(BaseModel):
    field: str
    line_index: int | None = None
    description: str | None = None
    expected: Any = None
    actual: Any = None
    difference: float | None = None
    explanation: str


class POMatchReport(BaseModel):
    po_number: str | None = None
    po_found: bool = False
    matched: bool = False
    supplier_gstin_match: bool | None = None
    total_match: bool | None = None
    mismatches: list[POMismatch] = Field(default_factory=list)
    summary: str = ""


class POLineItemSchema(BaseModel):
    description: str
    hsn_sac: str | None = None
    quantity: float
    unit_price: float
    taxable_value: float | None = None
    tax_rate_percent: float = 0.0
    tax_amount: float | None = None


class POCreateRequest(BaseModel):
    po_number: str
    supplier_name: str
    supplier_gstin: str | None = None
    buyer_name: str | None = None
    buyer_gstin: str | None = None
    po_date: str | None = None
    currency: str = "INR"
    subtotal: float | None = None
    cgst: float = 0.0
    sgst: float = 0.0
    igst: float = 0.0
    total: float | None = None
    line_items: list[POLineItemSchema] = Field(default_factory=list)


class ReviewRequest(BaseModel):
    decision: str  # "APPROVE" | "REJECT" | "NEEDS_REVIEW"
    reviewer_id: str
    notes: str | None = None
    corrected_fields: dict[str, Any] | None = None


class DocumentProcessingResult(BaseModel):
    document_id: str
    batch_id: str | None = None
    original_filename: str
    mime_type: str
    page_count: int
    status: ApprovalStatus
    reader_name: str
    model_name: str
    prompt_version: str
    extraction_attempts: int = 1
    latency_seconds: float = 0.0
    raw_extraction: dict[str, Any] | None = None
    normalised_extraction: InvoiceNormalised | None = None
    validation_results: list[RuleResult] = Field(default_factory=list)
    po_match: POMatchReport | None = None
    error_message: str | None = None
    created_at: datetime | None = None
