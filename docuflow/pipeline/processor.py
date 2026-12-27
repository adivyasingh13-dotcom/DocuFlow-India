"""End-to-end DocuFlow India document processing pipeline."""

from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path

from sqlalchemy.orm import Session

from docuflow.config import get_settings, load_prompt_text
from docuflow.models.patram_client import DocumentReader, ReaderError
from docuflow.normalise.normaliser import normalise_invoice
from docuflow.pipeline.ingestion import validate_and_store_upload
from docuflow.pipeline.json_parser import parse_with_single_repair
from docuflow.pipeline.renderer import render_document_pages
from docuflow.schemas import ApprovalStatus, DocumentProcessingResult
from docuflow.storage.database import DocumentRecord
from docuflow.storage.repository import (
    find_approved_duplicate,
    get_po_by_number,
    log_audit_event,
)
from docuflow.validation.rules import validate_invoice

logger = logging.getLogger(__name__)


def process_uploaded_document(
    *,
    db: Session,
    data: bytes,
    original_filename: str,
    reader: DocumentReader,
    batch_id: str | None = None,
    prompt_path: Path | None = None,
    repair_prompt_path: Path | None = None,
) -> DocumentProcessingResult:
    """Run full pipeline: ingest -> render -> Patram -> parse/repair -> normalise -> validate -> store."""
    settings = get_settings()
    p_path = prompt_path or settings.prompt_path
    rp_path = repair_prompt_path or settings.repair_prompt_path
    prompt_version = p_path.stem

    ingested = validate_and_store_upload(data=data, original_filename=original_filename)
    doc_batch = batch_id or uuid.uuid4().hex[:12]

    t0 = time.perf_counter()
    try:
        pages = render_document_pages(ingested.stored_path, ingested.mime_type)
    except Exception as exc:
        latency = round(time.perf_counter() - t0, 4)
        rec = DocumentRecord(
            id=ingested.document_id,
            batch_id=doc_batch,
            original_filename=ingested.original_filename,
            stored_filename=ingested.stored_filename,
            mime_type=ingested.mime_type,
            size_bytes=ingested.size_bytes,
            sha256=ingested.sha256,
            page_count=ingested.page_count,
            status=ApprovalStatus.EXTRACTION_FAILED.value,
            reader_name=reader.reader_name,
            model_name=reader.model_name,
            prompt_version=prompt_version,
            extraction_attempts=0,
            latency_seconds=latency,
            error_message=f"Rendering failed: {exc}",
        )
        db.add(rec)
        db.commit()
        log_audit_event(db, "DOCUMENT_PROCESSED", ingested.document_id, status=rec.status)
        return DocumentProcessingResult(
            document_id=rec.id,
            batch_id=rec.batch_id,
            original_filename=rec.original_filename,
            mime_type=rec.mime_type,
            page_count=rec.page_count,
            status=ApprovalStatus.EXTRACTION_FAILED,
            reader_name=rec.reader_name,
            model_name=rec.model_name,
            prompt_version=prompt_version,
            extraction_attempts=0,
            latency_seconds=latency,
            error_message=rec.error_message,
            created_at=rec.created_at,
        )

    extract_prompt = load_prompt_text(p_path)
    repair_prompt = load_prompt_text(rp_path)

    try:
        resp = reader.read_pages(pages, extract_prompt)
        initial_text = resp.text
    except ReaderError as exc:
        latency = round(time.perf_counter() - t0, 4)
        rec = DocumentRecord(
            id=ingested.document_id,
            batch_id=doc_batch,
            original_filename=ingested.original_filename,
            stored_filename=ingested.stored_filename,
            mime_type=ingested.mime_type,
            size_bytes=ingested.size_bytes,
            sha256=ingested.sha256,
            page_count=len(pages),
            status=ApprovalStatus.EXTRACTION_FAILED.value,
            reader_name=reader.reader_name,
            model_name=reader.model_name,
            prompt_version=prompt_version,
            extraction_attempts=1,
            latency_seconds=latency,
            error_message=str(exc),
        )
        db.add(rec)
        db.commit()
        log_audit_event(db, "EXTRACTION_ERROR", ingested.document_id, status=rec.status)
        return DocumentProcessingResult(
            document_id=rec.id,
            batch_id=rec.batch_id,
            original_filename=rec.original_filename,
            mime_type=rec.mime_type,
            page_count=rec.page_count,
            status=ApprovalStatus.EXTRACTION_FAILED,
            reader_name=rec.reader_name,
            model_name=rec.model_name,
            prompt_version=prompt_version,
            extraction_attempts=1,
            latency_seconds=latency,
            error_message=rec.error_message,
            created_at=rec.created_at,
        )

    parsed = parse_with_single_repair(reader, initial_text, repair_prompt)
    if not parsed.success or parsed.parsed is None:
        latency = round(time.perf_counter() - t0, 4)
        rec = DocumentRecord(
            id=ingested.document_id,
            batch_id=doc_batch,
            original_filename=ingested.original_filename,
            stored_filename=ingested.stored_filename,
            mime_type=ingested.mime_type,
            size_bytes=ingested.size_bytes,
            sha256=ingested.sha256,
            page_count=len(pages),
            status=ApprovalStatus.EXTRACTION_FAILED.value,
            reader_name=reader.reader_name,
            model_name=reader.model_name,
            prompt_version=prompt_version,
            extraction_attempts=parsed.attempts,
            latency_seconds=latency,
            error_message=parsed.error,
        )
        db.add(rec)
        db.commit()
        log_audit_event(db, "EXTRACTION_FAILED", ingested.document_id, status=rec.status)
        return DocumentProcessingResult(
            document_id=rec.id,
            batch_id=rec.batch_id,
            original_filename=rec.original_filename,
            mime_type=rec.mime_type,
            page_count=rec.page_count,
            status=ApprovalStatus.EXTRACTION_FAILED,
            reader_name=rec.reader_name,
            model_name=rec.model_name,
            prompt_version=prompt_version,
            extraction_attempts=parsed.attempts,
            latency_seconds=latency,
            error_message=rec.error_message,
            created_at=rec.created_at,
        )

    normalised = normalise_invoice(parsed.parsed)
    validation_results, po_match, status = validate_invoice(
        normalised,
        po_lookup=lambda num: get_po_by_number(db, num),
        duplicate_lookup=lambda gstin, inv_no: find_approved_duplicate(db, gstin, inv_no),
        current_document_id=ingested.document_id,
    )
    latency = round(time.perf_counter() - t0, 4)

    rec = DocumentRecord(
        id=ingested.document_id,
        batch_id=doc_batch,
        original_filename=ingested.original_filename,
        stored_filename=ingested.stored_filename,
        mime_type=ingested.mime_type,
        size_bytes=ingested.size_bytes,
        sha256=ingested.sha256,
        page_count=len(pages),
        status=status.value,
        reader_name=reader.reader_name,
        model_name=reader.model_name,
        prompt_version=prompt_version,
        extraction_attempts=parsed.attempts,
        latency_seconds=latency,
        invoice_number=normalised.invoice_number,
        invoice_date=normalised.invoice_date,
        supplier_name=normalised.supplier_name,
        supplier_gstin=normalised.supplier_gstin,
        po_number=normalised.po_number,
        total=normalised.total,
        raw_extraction_json=json.dumps(parsed.raw_dict, ensure_ascii=False),
        normalised_extraction_json=json.dumps(normalised.model_dump(), ensure_ascii=False),
        validation_results_json=json.dumps([r.model_dump() for r in validation_results], ensure_ascii=False),
        po_match_json=json.dumps(po_match.model_dump(), ensure_ascii=False) if po_match else None,
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)

    # Privacy-preserving audit log: IDs and rule outcomes only
    logger.info(
        "doc_processed id=%s status=%s attempts=%d latency=%.3fs",
        rec.id,
        rec.status,
        rec.extraction_attempts,
        rec.latency_seconds,
    )
    log_audit_event(
        db,
        "DOCUMENT_PROCESSED",
        document_id=rec.id,
        status=rec.status,
        validation_results=validation_results,
    )

    return DocumentProcessingResult(
        document_id=rec.id,
        batch_id=rec.batch_id,
        original_filename=rec.original_filename,
        mime_type=rec.mime_type,
        page_count=rec.page_count,
        status=status,
        reader_name=rec.reader_name,
        model_name=rec.model_name,
        prompt_version=rec.prompt_version,
        extraction_attempts=rec.extraction_attempts,
        latency_seconds=rec.latency_seconds,
        raw_extraction=parsed.raw_dict,
        normalised_extraction=normalised,
        validation_results=validation_results,
        po_match=po_match,
        created_at=rec.created_at,
    )
