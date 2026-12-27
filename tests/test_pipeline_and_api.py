"""Integration tests for ingestion security, JSON repair, eval guardrails, and FastAPI endpoints."""

from __future__ import annotations

import io
import json
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from docuflow.api.main import app, set_reader_override
from docuflow.models.patram_client import MockReader, build_reader
from docuflow.pipeline.ingestion import IngestionError, validate_and_store_upload
from docuflow.pipeline.json_parser import parse_with_single_repair
from docuflow.storage.database import get_session_factory, init_db
from docuflow.validation.rules import compute_gstin_check_char


def _make_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (300, 200), "white").save(buf, format="PNG")
    return buf.getvalue()


def _valid_gstin(state: str = "27", pan: str = "AABCA1234F") -> str:
    p = f"{state}{pan}1Z"
    return p + compute_gstin_check_char(p)


def test_ingestion_rejects_spoofed_extension(tmp_path):
    with pytest.raises(IngestionError, match="Unsupported file content"):
        validate_and_store_upload(b"MZ_NOT_A_PDF_EXECUTABLE", "invoice.pdf", upload_dir=tmp_path)


def test_ingestion_rejects_oversized_file(tmp_path):
    big = b"\x89PNG\r\n\x1a\n" + b"0" * (11 * 1024 * 1024)
    with pytest.raises(IngestionError, match="exceeds maximum limit"):
        validate_and_store_upload(big, "huge.png", upload_dir=tmp_path, max_file_size_mb=10)


def test_ingestion_saves_random_filename(tmp_path):
    png = _make_png_bytes()
    doc = validate_and_store_upload(png, "../../evil.png", upload_dir=tmp_path)
    assert doc.mime_type == "image/png"
    assert doc.original_filename == "evil.png"
    assert "evil" not in doc.stored_filename
    assert doc.stored_path.exists()


def test_json_repair_single_retry_succeeds_and_fails():
    valid_json = json.dumps(
        {
            "invoice_number": "INV-1",
            "invoice_date": "10/12/2026",
            "supplier": {"name": "Test Co", "gstin": _valid_gstin()},
            "buyer": {"name": None, "gstin": None},
            "po_number": None,
            "line_items": [],
            "subtotal": 100,
            "cgst": 9,
            "sgst": 9,
            "igst": 0,
            "total": 118,
            "currency": "INR",
            "page_numbers_used": [1],
        }
    )
    reader = MockReader(responses=[valid_json])
    res = parse_with_single_repair(reader, "{bad json", "Repair: {raw_output}")
    assert res.success is True
    assert res.attempts == 2

    bad_reader = MockReader(responses=["still not json"])
    res2 = parse_with_single_repair(bad_reader, "{bad json", "Repair: {raw_output}")
    assert res2.success is False
    assert res2.attempts == 2


def test_mock_reader_prohibited_by_default_and_eval():
    with pytest.raises(ValueError, match="strictly prohibited"):
        build_reader(reader_type="mock", allow_mock=False)

    proc = subprocess.run(
        [sys.executable, "-m", "eval.run_eval", "--reader", "mock"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "forbidden" in proc.stderr.lower()


def test_api_end_to_end_lifecycle():
    init_db()
    sup_gstin = _valid_gstin("27", "AABCA9999F")
    po_number = f"PO-API-TEST-001"
    inv_payload = {
        "invoice_number": "INV-API-101",
        "invoice_date": "12/12/2026",
        "supplier": {"name": "API Test Supplier", "gstin": sup_gstin},
        "buyer": {"name": "API Buyer", "gstin": _valid_gstin("29", "AABCB8888D")},
        "po_number": po_number,
        "line_items": [
            {
                "description": "Office Chairs",
                "hsn_sac": "9401",
                "quantity": 12,
                "unit_price": 2000.0,
                "taxable_value": 24000.0,
                "tax_rate_percent": 18.0,
                "tax_amount": 4320.0,
            }
        ],
        "subtotal": 24000.0,
        "cgst": 0.0,
        "sgst": 0.0,
        "igst": 4320.0,
        "total": 28320.0,
        "currency": "INR",
        "page_numbers_used": [1],
    }
    set_reader_override(MockReader(responses=[json.dumps(inv_payload)]))
    try:
        with TestClient(app) as client:
            # Health
            h = client.get("/health")
            assert h.status_code == 200

            # Create PO expecting 10 units (invoice has 12 -> triggers R11 mismatch!)
            po_resp = client.post(
                "/pos",
                json={
                    "po_number": po_number,
                    "supplier_name": "API Test Supplier",
                    "supplier_gstin": sup_gstin,
                    "igst": 3600.0,
                    "line_items": [
                        {
                            "description": "Office Chairs",
                            "hsn_sac": "9401",
                            "quantity": 10,
                            "unit_price": 2000.0,
                            "tax_rate_percent": 18.0,
                        }
                    ],
                },
            )
            assert po_resp.status_code in {201, 409}

            # Upload invoice
            up = client.post(
                "/documents",
                files={"file": ("test_invoice.png", _make_png_bytes(), "image/png")},
                data={"batch_id": "pytest_batch"},
            )
            assert up.status_code == 201
            doc = up.json()
            doc_id = doc["document_id"]
            assert doc["status"] == "NEEDS_REVIEW"
            assert doc["po_match"]["matched"] is False

            # Retrieve
            got = client.get(f"/documents/{doc_id}")
            assert got.status_code == 200
            assert got.json()["invoice_number"] == "INV-API-101"

            # Human review
            rev = client.post(
                f"/documents/{doc_id}/review",
                json={"decision": "REJECT", "reviewer_id": "qa@docuflow.local", "notes": "Overbilled by 2 chairs"},
            )
            assert rev.status_code == 200
            assert rev.json()["status"] == "REVIEWED_REJECTED"

            # CSV Export
            csv_resp = client.get("/batches/pytest_batch/export.csv")
            assert csv_resp.status_code == 200
            assert "INV-API-101" in csv_resp.text
            assert "docuflow_export_pytest_batch.csv" in csv_resp.headers.get("content-disposition", "")

            # Privacy-safe audit logs (no supplier name or invoice amount inside audit records)
            audits = client.get("/audit-logs")
            assert audits.status_code == 200
            audit_blob = json.dumps(audits.json())
            assert doc_id in audit_blob
            assert "API Test Supplier" not in audit_blob
            assert "28320" not in audit_blob
    finally:
        set_reader_override(None)
        # Clean up test records from default DB so UI starts fresh
        from docuflow.storage.database import DocumentRecord, PurchaseOrderRecord

        db = get_session_factory()()
        try:
            db.query(DocumentRecord).filter(DocumentRecord.batch_id == "pytest_batch").delete()
            po_obj = db.query(PurchaseOrderRecord).filter(PurchaseOrderRecord.po_number == po_number).first()
            if po_obj:
                db.delete(po_obj)
            db.commit()
        finally:
            db.close()
