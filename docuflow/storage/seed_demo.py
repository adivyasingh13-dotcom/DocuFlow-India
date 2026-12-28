"""Seed SQLite database with synthetic Purchase Orders for interactive demo & testing."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from sqlalchemy import select

from docuflow.config import get_settings, load_gst_config
from docuflow.normalise.normaliser import normalise_invoice
from docuflow.schemas import ABSTAIN_TOKEN, POCreateRequest, POLineItemSchema
from docuflow.storage.database import DocumentRecord, get_session_factory, init_db
from docuflow.storage.repository import (
    create_purchase_order,
    find_approved_duplicate,
    get_po_by_number,
    log_audit_event,
)
from docuflow.validation.rules import compute_gstin_check_char, validate_invoice

DEMO_READER_NAME = "GROUND_TRUTH_DEMO_NO_MODEL"
DEMO_MODEL_NAME = "synth/generated (NO AI MODEL)"

# Curated showcase from synth/generated/dev/manifest.jsonl covering clean approvals
# plus key failure modes across R1-R13, PO matching, and ABSTAIN handling.
_CURATED_DEMO_IDS = (
    "dev_0001",  # clean -> AUTO_APPROVED (matched PO)
    "dev_0002",  # clean -> AUTO_APPROVED (matched PO)
    "dev_0010",  # line_total_error (R1)
    "dev_0009",  # tax_error (R2, R4)
    "dev_0006",  # grand_total_error (R5)
    "dev_0045",  # invalid_gstin (R8)
    "dev_0003",  # missing_po (R10)
    "dev_0021",  # po_quantity_mismatch (R11)
    "dev_0049",  # po_supplier_gstin_mismatch (R12)
    "dev_0037",  # unreadable_field (ABSTAIN -> R13)
)


def _gstin(state: str, pan: str) -> str:
    prefix = f"{state}{pan}1Z"
    return prefix + compute_gstin_check_char(prefix)


def seed_demo_pos() -> int:
    """Insert 4 synthetic purchase orders (idempotent). Returns count added."""
    init_db()
    factory = get_session_factory()
    db = factory()
    added = 0
    try:
        samples = [
            # Canonical hackathon demo PO (Office Chairs: 100 x ₹2,000 = ₹2,00,000)
            POCreateRequest(
                po_number="PO-2026-CHAIRS",
                supplier_name="Aarav Office Solutions Pvt Ltd",
                supplier_gstin=_gstin("27", "AABCA1234F"),
                buyer_name="BharatTech Enterprises Pvt Ltd",
                buyer_gstin=_gstin("29", "AABCB4321D"),
                po_date="2026-12-01",
                currency="INR",
                subtotal=200000.0,
                igst=36000.0,
                total=236000.0,
                line_items=[
                    POLineItemSchema(
                        description="Office Chairs",
                        hsn_sac="9401",
                        quantity=100,
                        unit_price=2000.0,
                        taxable_value=200000.0,
                        tax_rate_percent=18.0,
                        tax_amount=36000.0,
                    )
                ],
            ),
            POCreateRequest(
                po_number="PO-2026-1001",
                supplier_name="Sri Lakshmi Stationers & Printers",
                supplier_gstin=_gstin("33", "AAECS5678G"),
                buyer_name="BharatTech Enterprises Pvt Ltd",
                buyer_gstin=_gstin("33", "AABCB4321D"),
                po_date="2026-12-05",
                currency="INR",
                subtotal=24000.0,
                cgst=1440.0,
                sgst=1440.0,
                total=26880.0,
                line_items=[
                    POLineItemSchema(
                        description="A4 Copier Paper Ream (75 GSM)",
                        hsn_sac="4802",
                        quantity=100,
                        unit_price=240.0,
                        taxable_value=24000.0,
                        tax_rate_percent=12.0,
                        tax_amount=2880.0,
                    )
                ],
            ),
            POCreateRequest(
                po_number="PO-2026-1002",
                supplier_name="Deccan IT Peripherals Pvt Ltd",
                supplier_gstin=_gstin("36", "AABCD7890L"),
                buyer_name="IndusRetail Networks LLP",
                buyer_gstin=_gstin("36", "AABCI8765E"),
                po_date="2026-12-08",
                currency="INR",
                subtotal=64000.0,
                cgst=5760.0,
                sgst=5760.0,
                total=75520.0,
                line_items=[
                    POLineItemSchema(
                        description="Laser Printer Toner Cartridge",
                        hsn_sac="8443",
                        quantity=20,
                        unit_price=3200.0,
                        taxable_value=64000.0,
                        tax_rate_percent=18.0,
                        tax_amount=11520.0,
                    )
                ],
            ),
            POCreateRequest(
                po_number="PO-2026-1003",
                supplier_name="Rajputana Furniture Works",
                supplier_gstin=_gstin("08", "AABCR9900V"),
                buyer_name="Pragati Infra Systems Ltd",
                buyer_gstin=_gstin("07", "AABCP2109F"),
                po_date="2026-12-10",
                currency="INR",
                subtotal=85000.0,
                igst=15300.0,
                total=100300.0,
                line_items=[
                    POLineItemSchema(
                        description="Executive Workstation Desk",
                        hsn_sac="9403",
                        quantity=10,
                        unit_price=8500.0,
                        taxable_value=85000.0,
                        tax_rate_percent=18.0,
                        tax_amount=15300.0,
                    )
                ],
            ),
        ]
        for po in samples:
            if get_po_by_number(db, po.po_number) is None:
                create_purchase_order(db, po)
                added += 1
        return added
    finally:
        db.close()


def load_demo_verification_batch() -> tuple[int, int]:
    """Load 10 synthetic dev invoices through the REAL normaliser & R1-R13 validator.

    IMPORTANT: This does NOT run Patram 1.5 or any AI model. It feeds ground-truth
    synthetic JSON from `synth/generated/dev/` directly into the deterministic
    normalisation, validation (R1-R13), and PO-matching engine so judges can explore
    every dashboard page interactively on a CPU-only host.

    Idempotent. Returns (documents_added, purchase_orders_added).
    """
    init_db()
    settings = get_settings()
    gst_cfg = load_gst_config()
    dev_dir: Path = settings.base_dir / "synth" / "generated" / "dev"
    manifest_path = dev_dir / "manifest.jsonl"
    po_path = dev_dir / "purchase_orders.json"
    if not manifest_path.exists() or not po_path.exists():
        raise FileNotFoundError(f"Synthetic dev manifest or PO file missing under {dev_dir}")

    rows_by_id = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            rows_by_id[obj["document_id"]] = obj

    po_by_num = {
        p["po_number"].strip().upper(): p
        for p in json.loads(po_path.read_text(encoding="utf-8"))
        if p.get("po_number")
    }

    factory = get_session_factory()
    db = factory()
    docs_added = 0
    pos_added = 0
    try:
        for doc_key in _CURATED_DEMO_IDS:
            row = rows_by_id.get(doc_key)
            if row is None:
                continue

            # Seed corresponding synthetic PO first (when present)
            po_num = row.get("po_number")
            if po_num and po_num.strip().upper() in po_by_num:
                po_raw = po_by_num[po_num.strip().upper()]
                if get_po_by_number(db, po_raw["po_number"]) is None:
                    req = POCreateRequest(
                        po_number=po_raw["po_number"],
                        supplier_name=po_raw["supplier_name"],
                        supplier_gstin=po_raw.get("supplier_gstin"),
                        buyer_name=po_raw.get("buyer_name"),
                        buyer_gstin=po_raw.get("buyer_gstin"),
                        po_date=po_raw.get("po_date"),
                        currency=po_raw.get("currency", "INR"),
                        subtotal=po_raw.get("subtotal"),
                        cgst=po_raw.get("cgst") or 0.0,
                        sgst=po_raw.get("sgst") or 0.0,
                        igst=po_raw.get("igst") or 0.0,
                        total=po_raw.get("total"),
                        line_items=[POLineItemSchema(**li) for li in po_raw.get("line_items", [])],
                    )
                    create_purchase_order(db, req)
                    pos_added += 1

            rec_id = f"demo-{doc_key}"
            existing = db.execute(select(DocumentRecord).where(DocumentRecord.id == rec_id)).scalar_one_or_none()
            if existing is not None:
                continue

            gt = json.loads(json.dumps(row["ground_truth"]))
            for field in row.get("abstained_fields", []):
                if field in gt:
                    gt[field] = ABSTAIN_TOKEN

            raw_bytes = json.dumps(gt, sort_keys=True, ensure_ascii=False).encode("utf-8")
            t0 = time.perf_counter()
            normalised = normalise_invoice(gt)
            validation_results, po_match, status = validate_invoice(
                normalised,
                po_lookup=lambda num: get_po_by_number(db, num),
                duplicate_lookup=lambda gstin, inv_no: find_approved_duplicate(db, gstin, inv_no),
                gst_config=gst_cfg,
                current_document_id=rec_id,
            )
            latency = round(time.perf_counter() - t0, 4)

            rec = DocumentRecord(
                id=rec_id,
                batch_id="demo_validation_only",
                original_filename=f"DEMO_{doc_key}_{row['error_type']}.json",
                stored_filename="",
                mime_type="application/json",
                size_bytes=len(raw_bytes),
                sha256=hashlib.sha256(raw_bytes).hexdigest(),
                page_count=1,
                status=status.value,
                reader_name=DEMO_READER_NAME,
                model_name=DEMO_MODEL_NAME,
                prompt_version="ground_truth_demo",
                extraction_attempts=0,
                latency_seconds=latency,
                invoice_number=normalised.invoice_number,
                invoice_date=normalised.invoice_date,
                supplier_name=normalised.supplier_name,
                supplier_gstin=normalised.supplier_gstin,
                po_number=normalised.po_number,
                total=normalised.total,
                raw_extraction_json=json.dumps(gt, ensure_ascii=False),
                normalised_extraction_json=json.dumps(normalised.model_dump(), ensure_ascii=False),
                validation_results_json=json.dumps([r.model_dump() for r in validation_results], ensure_ascii=False),
                po_match_json=json.dumps(po_match.model_dump(), ensure_ascii=False) if po_match else None,
            )
            db.add(rec)
            db.commit()
            log_audit_event(
                db,
                "DEMO_VALIDATION_LOADED",
                document_id=rec.id,
                actor="demo_loader",
                status=rec.status,
                validation_results=validation_results,
            )
            docs_added += 1

        return docs_added, pos_added
    finally:
        db.close()


if __name__ == "__main__":
    n = seed_demo_pos()
    print(f"Seeded {n} synthetic purchase order(s).")
