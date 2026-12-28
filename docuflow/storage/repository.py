"""Repository helpers for documents, purchase orders, duplicates, reviews, and exports."""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.orm import Session, joinedload

from docuflow.schemas import ApprovalStatus, POCreateRequest, RuleResult
from docuflow.storage.database import (
    AuditLogRecord,
    DocumentRecord,
    POLineItemRecord,
    PurchaseOrderRecord,
    ReviewDecisionRecord,
)


def po_record_to_dict(po: PurchaseOrderRecord) -> dict[str, Any]:
    return {
        "id": po.id,
        "po_number": po.po_number,
        "supplier_name": po.supplier_name,
        "supplier_gstin": po.supplier_gstin,
        "buyer_name": po.buyer_name,
        "buyer_gstin": po.buyer_gstin,
        "po_date": po.po_date,
        "currency": po.currency,
        "subtotal": po.subtotal,
        "cgst": po.cgst,
        "sgst": po.sgst,
        "igst": po.igst,
        "total": po.total,
        "created_at": po.created_at.isoformat() if po.created_at else None,
        "line_items": [
            {
                "id": li.id,
                "description": li.description,
                "hsn_sac": li.hsn_sac,
                "quantity": li.quantity,
                "unit_price": li.unit_price,
                "taxable_value": li.taxable_value,
                "tax_rate_percent": li.tax_rate_percent,
                "tax_amount": li.tax_amount,
            }
            for li in sorted(po.line_items, key=lambda x: x.id or 0)
        ],
    }


def create_purchase_order(db: Session, payload: POCreateRequest) -> PurchaseOrderRecord:
    """Create or replace line items for a purchase order, computing totals deterministically if omitted."""
    existing = db.execute(
        select(PurchaseOrderRecord).where(PurchaseOrderRecord.po_number == payload.po_number.strip())
    ).scalar_one_or_none()
    if existing is not None:
        raise ValueError(f"Purchase order '{payload.po_number}' already exists.")

    items_records: list[POLineItemRecord] = []
    computed_subtotal = 0.0
    computed_tax = 0.0
    for item in payload.line_items:
        taxable = item.taxable_value if item.taxable_value is not None else round(item.quantity * item.unit_price, 2)
        tax_amt = (
            item.tax_amount
            if item.tax_amount is not None
            else round(taxable * (item.tax_rate_percent / 100.0), 2)
        )
        computed_subtotal += taxable
        computed_tax += tax_amt
        items_records.append(
            POLineItemRecord(
                description=item.description.strip(),
                hsn_sac=item.hsn_sac,
                quantity=item.quantity,
                unit_price=item.unit_price,
                taxable_value=round(taxable, 2),
                tax_rate_percent=item.tax_rate_percent,
                tax_amount=round(tax_amt, 2),
            )
        )

    subtotal = payload.subtotal if payload.subtotal is not None else round(computed_subtotal, 2)
    cgst = payload.cgst
    sgst = payload.sgst
    igst = payload.igst
    if cgst == 0.0 and sgst == 0.0 and igst == 0.0 and computed_tax > 0:
        cgst = round(computed_tax / 2.0, 2)
        sgst = round(computed_tax - cgst, 2)
    total = payload.total if payload.total is not None else round(subtotal + cgst + sgst + igst, 2)

    po = PurchaseOrderRecord(
        po_number=payload.po_number.strip(),
        supplier_name=payload.supplier_name.strip(),
        supplier_gstin=payload.supplier_gstin.strip().upper() if payload.supplier_gstin else None,
        buyer_name=payload.buyer_name.strip() if payload.buyer_name else None,
        buyer_gstin=payload.buyer_gstin.strip().upper() if payload.buyer_gstin else None,
        po_date=payload.po_date,
        currency=payload.currency or "INR",
        subtotal=round(subtotal, 2),
        cgst=round(cgst, 2),
        sgst=round(sgst, 2),
        igst=round(igst, 2),
        total=round(total, 2),
        line_items=items_records,
    )
    db.add(po)
    db.commit()
    db.refresh(po)
    return po


def get_po_by_number(db: Session, po_number: str) -> dict[str, Any] | None:
    if not po_number:
        return None
    stmt = (
        select(PurchaseOrderRecord)
        .options(joinedload(PurchaseOrderRecord.line_items))
        .where(PurchaseOrderRecord.po_number.ilike(po_number.strip()))
    )
    po = db.execute(stmt).unique().scalar_one_or_none()
    return po_record_to_dict(po) if po else None


def list_purchase_orders(db: Session, query: str | None = None) -> list[dict[str, Any]]:
    stmt = select(PurchaseOrderRecord).options(joinedload(PurchaseOrderRecord.line_items))
    if query and query.strip():
        q = f"%{query.strip()}%"
        stmt = stmt.where(
            or_(
                PurchaseOrderRecord.po_number.ilike(q),
                PurchaseOrderRecord.supplier_name.ilike(q),
                PurchaseOrderRecord.supplier_gstin.ilike(q),
            )
        )
    stmt = stmt.order_by(PurchaseOrderRecord.created_at.desc())
    pos = db.execute(stmt).unique().scalars().all()
    return [po_record_to_dict(po) for po in pos]


def find_approved_duplicate(db: Session, supplier_gstin: str, invoice_number: str) -> str | None:
    approved_statuses = (ApprovalStatus.AUTO_APPROVED.value, ApprovalStatus.REVIEWED_APPROVED.value)
    stmt = (
        select(DocumentRecord.id)
        .where(DocumentRecord.supplier_gstin == supplier_gstin.strip().upper())
        .where(DocumentRecord.invoice_number == invoice_number.strip())
        .where(DocumentRecord.status.in_(approved_statuses))
        .limit(1)
    )
    return db.execute(stmt).scalar_one_or_none()


def log_audit_event(
    db: Session,
    event_type: str,
    document_id: str | None = None,
    actor: str = "system",
    status: str | None = None,
    validation_results: list[RuleResult] | None = None,
) -> None:
    """Record privacy-safe audit log containing IDs and rule outcomes only (no invoice contents)."""
    summary = None
    if validation_results is not None:
        summary = json.dumps({r.rule_id: r.outcome.value for r in validation_results})
    entry = AuditLogRecord(
        document_id=document_id,
        event_type=event_type,
        actor=actor,
        status=status,
        rule_outcomes_summary=summary,
    )
    db.add(entry)
    db.commit()


def document_record_to_dict(doc: DocumentRecord, include_reviews: bool = True) -> dict[str, Any]:
    out = {
        "document_id": doc.id,
        "batch_id": doc.batch_id,
        "original_filename": doc.original_filename,
        "mime_type": doc.mime_type,
        "size_bytes": doc.size_bytes,
        "sha256": doc.sha256,
        "page_count": doc.page_count,
        "status": doc.status,
        "reader_name": doc.reader_name,
        "model_name": doc.model_name,
        "prompt_version": doc.prompt_version,
        "extraction_attempts": doc.extraction_attempts,
        "latency_seconds": doc.latency_seconds,
        "invoice_number": doc.invoice_number,
        "invoice_date": doc.invoice_date,
        "supplier_name": doc.supplier_name,
        "supplier_gstin": doc.supplier_gstin,
        "po_number": doc.po_number,
        "total": doc.total,
        "raw_extraction": json.loads(doc.raw_extraction_json) if doc.raw_extraction_json else None,
        "normalised_extraction": (
            json.loads(doc.normalised_extraction_json) if doc.normalised_extraction_json else None
        ),
        "validation_results": json.loads(doc.validation_results_json) if doc.validation_results_json else [],
        "po_match": json.loads(doc.po_match_json) if doc.po_match_json else None,
        "error_message": doc.error_message,
        "created_at": doc.created_at.isoformat() if doc.created_at else None,
        "updated_at": doc.updated_at.isoformat() if doc.updated_at else None,
    }
    if include_reviews:
        out["reviews"] = [
            {
                "id": r.id,
                "reviewer_id": r.reviewer_id,
                "decision": r.decision,
                "notes": r.notes,
                "corrected_fields": json.loads(r.corrected_fields_json) if r.corrected_fields_json else None,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in doc.reviews
        ]
    return out


def export_batch_csv(db: Session, batch_id: str | None = None) -> str:
    """Export batch (or all documents) to structured CSV without exposing filesystem paths."""
    stmt = select(DocumentRecord)
    if batch_id and batch_id != "all":
        stmt = stmt.where(DocumentRecord.batch_id == batch_id)
    stmt = stmt.order_by(DocumentRecord.created_at.desc())
    docs = db.execute(stmt).scalars().all()

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "document_id",
            "batch_id",
            "original_filename",
            "status",
            "invoice_number",
            "invoice_date",
            "supplier_name",
            "supplier_gstin",
            "po_number",
            "total",
            "failed_rules",
            "po_mismatches_count",
            "reader_name",
            "model_name",
            "prompt_version",
            "latency_seconds",
            "created_at",
        ]
    )
    for d in docs:
        rules = json.loads(d.validation_results_json) if d.validation_results_json else []
        failed = ",".join(r["rule_id"] for r in rules if r.get("outcome") == "FAIL")
        po_m = json.loads(d.po_match_json) if d.po_match_json else None
        mismatch_count = len(po_m.get("mismatches", [])) if po_m else 0
        writer.writerow(
            [
                d.id,
                d.batch_id or "",
                d.original_filename,
                d.status,
                d.invoice_number or "",
                d.invoice_date or "",
                d.supplier_name or "",
                d.supplier_gstin or "",
                d.po_number or "",
                f"{d.total:.2f}" if d.total is not None else "",
                failed,
                mismatch_count,
                d.reader_name,
                d.model_name,
                d.prompt_version,
                f"{d.latency_seconds:.3f}",
                d.created_at.isoformat() if d.created_at else "",
            ]
        )
    return buf.getvalue()
