"""Interactive synthetic verification demo loader (NO AI model)."""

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
from docuflow.validation.rules import validate_invoice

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
