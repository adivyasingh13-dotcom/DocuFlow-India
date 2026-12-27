"""FastAPI backend service for DocuFlow India — Zero Silent Errors."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from docuflow.config import get_settings
from docuflow.models.patram_client import DocumentReader, build_reader
from docuflow.pipeline.ingestion import IngestionError
from docuflow.pipeline.processor import process_uploaded_document
from docuflow.schemas import ApprovalStatus, POCreateRequest, ReviewRequest
from docuflow.storage.database import (
    AuditLogRecord,
    DocumentRecord,
    ReviewDecisionRecord,
    get_db,
    init_db,
)
from docuflow.storage.repository import (
    create_purchase_order,
    document_record_to_dict,
    export_batch_csv,
    get_po_by_number,
    list_purchase_orders,
    log_audit_event,
)

settings = get_settings()
logging.basicConfig(level=getattr(logging, settings.log_level, logging.INFO))
logger = logging.getLogger("docuflow.api")

_READER_OVERRIDE: DocumentReader | None = None


def set_reader_override(reader: DocumentReader | None) -> None:
    """Allow automated tests to inject a unit-test DocumentReader cleanly."""
    global _READER_OVERRIDE
    _READER_OVERRIDE = reader


def get_reader() -> DocumentReader:
    if _READER_OVERRIDE is not None:
        return _READER_OVERRIDE
    return build_reader(settings=settings, allow_mock=False)


def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Optional API-key guard (active only when DOCUFLOW_API_KEY env var is configured)."""
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="DocuFlow India API",
    description=(
        "AI-Powered Indian Invoice Verification, Purchase Order Matching and Silent-Error "
        "Prevention System (BharatGen Patram Innovision 2026 | Track 3)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "docuflow-india",
        "configured_reader": settings.reader_type,
        "configured_model": settings.patram_model_id,
    }


@app.post("/documents", status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    batch_id: str | None = Form(default=None),
    db: Session = Depends(get_db),
    reader: DocumentReader = Depends(get_reader),
    _auth: None = Depends(verify_api_key),
) -> dict[str, Any]:
    """Upload a PDF, PNG, or JPG invoice and execute the verification pipeline."""
    try:
        data = await file.read()
        result = process_uploaded_document(
            db=db,
            data=data,
            original_filename=file.filename or "upload",
            reader=reader,
            batch_id=batch_id,
        )
        return result.model_dump(mode="json")
    except IngestionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Document processing failed unexpectedly")
        raise HTTPException(status_code=500, detail="Internal error while processing document.") from exc


@app.get("/documents")
def list_documents(
    status: str | None = Query(default=None),
    batch_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    stmt = select(DocumentRecord).options(joinedload(DocumentRecord.reviews))
    if status:
        stmt = stmt.where(DocumentRecord.status == status)
    if batch_id:
        stmt = stmt.where(DocumentRecord.batch_id == batch_id)
    stmt = stmt.order_by(DocumentRecord.created_at.desc()).limit(limit)
    docs = db.execute(stmt).unique().scalars().all()
    return [document_record_to_dict(d, include_reviews=False) for d in docs]


@app.get("/documents/{document_id}")
def get_document(document_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    stmt = (
        select(DocumentRecord)
        .options(joinedload(DocumentRecord.reviews))
        .where(DocumentRecord.id == document_id)
    )
    doc = db.execute(stmt).unique().scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return document_record_to_dict(doc, include_reviews=True)


@app.get("/documents/{document_id}/preview")
def get_document_preview(document_id: str, db: Session = Depends(get_db)):
    doc = db.execute(select(DocumentRecord).where(DocumentRecord.id == document_id)).scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    upload_dir = settings.upload_dir.resolve()
    target = (upload_dir / doc.stored_filename).resolve()
    if target.parent != upload_dir or not target.exists():
        raise HTTPException(status_code=404, detail="Stored file unavailable.")
    return FileResponse(path=str(target), media_type=doc.mime_type, filename=doc.original_filename)


@app.post("/documents/{document_id}/review")
def submit_review(
    document_id: str,
    payload: ReviewRequest,
    db: Session = Depends(get_db),
    _auth: None = Depends(verify_api_key),
) -> dict[str, Any]:
    doc = db.execute(select(DocumentRecord).where(DocumentRecord.id == document_id)).scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    decision = payload.decision.strip().upper()
    if decision not in {"APPROVE", "REJECT", "NEEDS_REVIEW"}:
        raise HTTPException(status_code=400, detail="decision must be APPROVE, REJECT, or NEEDS_REVIEW.")
    if not payload.reviewer_id or not payload.reviewer_id.strip():
        raise HTTPException(status_code=400, detail="reviewer_id is required for audit attribution.")

    review = ReviewDecisionRecord(
        document_id=document_id,
        reviewer_id=payload.reviewer_id.strip(),
        decision=decision,
        notes=payload.notes,
        corrected_fields_json=json.dumps(payload.corrected_fields, ensure_ascii=False)
        if payload.corrected_fields
        else None,
    )
    db.add(review)

    if decision == "APPROVE":
        doc.status = ApprovalStatus.REVIEWED_APPROVED.value
    elif decision == "REJECT":
        doc.status = ApprovalStatus.REVIEWED_REJECTED.value
    else:
        doc.status = ApprovalStatus.NEEDS_REVIEW.value

    if payload.corrected_fields:
        norm = json.loads(doc.normalised_extraction_json) if doc.normalised_extraction_json else {}
        norm.update(payload.corrected_fields)
        doc.normalised_extraction_json = json.dumps(norm, ensure_ascii=False)
        if "invoice_number" in payload.corrected_fields:
            doc.invoice_number = payload.corrected_fields["invoice_number"]
        if "invoice_date" in payload.corrected_fields:
            doc.invoice_date = payload.corrected_fields["invoice_date"]
        if "supplier_name" in payload.corrected_fields:
            doc.supplier_name = payload.corrected_fields["supplier_name"]
        if "supplier_gstin" in payload.corrected_fields:
            doc.supplier_gstin = payload.corrected_fields["supplier_gstin"]
        if "po_number" in payload.corrected_fields:
            doc.po_number = payload.corrected_fields["po_number"]
        if "total" in payload.corrected_fields:
            try:
                doc.total = float(payload.corrected_fields["total"])
            except (TypeError, ValueError):
                pass

    db.commit()
    db.refresh(doc)
    log_audit_event(db, "HUMAN_REVIEW", document_id=doc.id, actor=payload.reviewer_id.strip(), status=doc.status)
    return document_record_to_dict(doc, include_reviews=True)


@app.get("/batches/{batch_id}/export.csv")
def export_batch_as_csv(batch_id: str, db: Session = Depends(get_db)) -> PlainTextResponse:
    csv_text = export_batch_csv(db, batch_id=batch_id)
    filename = f"docuflow_export_{batch_id}.csv"
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/batches/{batch_id}/export.json")
def export_batch_as_json(batch_id: str, db: Session = Depends(get_db)) -> JSONResponse:
    stmt = select(DocumentRecord).options(joinedload(DocumentRecord.reviews))
    if batch_id != "all":
        stmt = stmt.where(DocumentRecord.batch_id == batch_id)
    stmt = stmt.order_by(DocumentRecord.created_at.desc())
    docs = db.execute(stmt).unique().scalars().all()
    payload = [document_record_to_dict(d, include_reviews=True) for d in docs]
    return JSONResponse(
        content=payload,
        headers={"Content-Disposition": f'attachment; filename="docuflow_export_{batch_id}.json"'},
    )


@app.post("/pos", status_code=201)
def create_po(
    payload: POCreateRequest,
    db: Session = Depends(get_db),
    _auth: None = Depends(verify_api_key),
) -> dict[str, Any]:
    try:
        po = create_purchase_order(db, payload)
        log_audit_event(db, "PO_CREATED", document_id=None, actor="api", status=po.po_number)
        return get_po_by_number(db, po.po_number) or {}
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/pos")
def get_pos(q: str | None = Query(default=None), db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    return list_purchase_orders(db, query=q)


@app.get("/pos/{po_number}")
def get_single_po(po_number: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    po = get_po_by_number(db, po_number)
    if po is None:
        raise HTTPException(status_code=404, detail=f"Purchase order '{po_number}' not found.")
    return po


@app.get("/audit-logs")
def get_audit_logs(limit: int = Query(default=100, ge=1, le=500), db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    stmt = select(AuditLogRecord).order_by(AuditLogRecord.created_at.desc()).limit(limit)
    rows = db.execute(stmt).scalars().all()
    return [
        {
            "id": r.id,
            "document_id": r.document_id,
            "event_type": r.event_type,
            "actor": r.actor,
            "status": r.status,
            "rule_outcomes_summary": json.loads(r.rule_outcomes_summary) if r.rule_outcomes_summary else None,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


@app.get("/evaluation/latest")
def get_latest_evaluation() -> dict[str, Any]:
    official_path = settings.results_dir / "results.json"
    stress_path = settings.results_dir / "validation_stress_test.json"
    out: dict[str, Any] = {
        "official_patram_eval": None,
        "validation_engine_stress_test": None,
    }
    if official_path.exists():
        cand = json.loads(official_path.read_text(encoding="utf-8"))
        rname = str(cand.get("reader_name", "")).lower()
        if cand.get("benchmark_type") == "PATRAM_END_TO_END" and "mock" not in rname and "oracle" not in rname:
            out["official_patram_eval"] = cand
    if stress_path.exists():
        out["validation_engine_stress_test"] = json.loads(stress_path.read_text(encoding="utf-8"))
    return out
