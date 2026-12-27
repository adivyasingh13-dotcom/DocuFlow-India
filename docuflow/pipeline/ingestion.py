"""Secure content-based document ingestion and storage."""

from __future__ import annotations

import hashlib
import io
import uuid
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from docuflow.config import get_settings, load_gst_config


class IngestionError(ValueError):
    """Raised when an uploaded document fails content, size, or page validation."""


@dataclass
class IngestedDocument:
    document_id: str
    stored_filename: str
    stored_path: Path
    original_filename: str
    mime_type: str
    size_bytes: int
    sha256: str
    page_count: int


_MAGIC_TO_MIME = {
    b"%PDF-": ("application/pdf", ".pdf"),
    b"\x89PNG\r\n\x1a\n": ("image/png", ".png"),
    b"\xff\xd8\xff": ("image/jpeg", ".jpg"),
}


def detect_mime_from_content(data: bytes) -> tuple[str, str]:
    """Identify file type strictly by magic bytes (ignores extension/content-type header)."""
    if not data:
        raise IngestionError("Uploaded file is empty.")
    for magic, (mime, ext) in _MAGIC_TO_MIME.items():
        if data.startswith(magic):
            return mime, ext
    raise IngestionError(
        "Unsupported file content. Only valid PDF, PNG, and JPEG files are accepted."
    )


def count_pdf_pages(data: bytes) -> int:
    """Count PDF pages using pypdfium2 (preferred) or PyMuPDF fallback."""
    try:
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(data)
        try:
            return len(doc)
        finally:
            doc.close()
    except ImportError:
        pass

    try:
        import fitz  # PyMuPDF

        doc = fitz.open(stream=data, filetype="pdf")
        try:
            return doc.page_count
        finally:
            doc.close()
    except ImportError as exc:
        raise IngestionError("Neither pypdfium2 nor PyMuPDF is installed for PDF inspection.") from exc


def _verify_image_integrity(data: bytes) -> None:
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
    except Exception as exc:
        raise IngestionError(f"Corrupted or invalid image file: {exc}") from exc


def _sanitise_original_name(filename: str) -> str:
    # Strip any directory traversal components
    name = Path(filename or "upload").name
    return name[:200] if name else "upload"


def validate_and_store_upload(
    data: bytes,
    original_filename: str,
    upload_dir: Path | None = None,
    max_file_size_mb: float | None = None,
    max_pdf_pages: int | None = None,
) -> IngestedDocument:
    """Validate uploaded bytes and persist under a random UUID filename."""
    settings = get_settings()
    gst_cfg = load_gst_config()
    upload_cfg = gst_cfg.get("upload", {})

    size_limit_mb = max_file_size_mb if max_file_size_mb is not None else float(upload_cfg.get("max_file_size_mb", 10))
    page_limit = max_pdf_pages if max_pdf_pages is not None else int(upload_cfg.get("max_pdf_pages", 5))
    max_bytes = int(size_limit_mb * 1024 * 1024)

    if len(data) > max_bytes:
        raise IngestionError(
            f"File size {len(data) / (1024 * 1024):.2f} MB exceeds maximum limit of {size_limit_mb:.0f} MB."
        )

    mime_type, ext = detect_mime_from_content(data)
    if mime_type == "application/pdf":
        try:
            page_count = count_pdf_pages(data)
        except IngestionError:
            raise
        except Exception as exc:
            raise IngestionError(f"Invalid or unreadable PDF document: {exc}") from exc
        if page_count < 1:
            raise IngestionError("PDF contains zero pages.")
        if page_count > page_limit:
            raise IngestionError(
                f"PDF has {page_count} pages, exceeding maximum allowed limit of {page_limit} pages."
            )
    else:
        _verify_image_integrity(data)
        page_count = 1

    target_dir = (upload_dir or settings.upload_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    doc_id = uuid.uuid4().hex
    stored_filename = f"{doc_id}{ext}"
    stored_path = (target_dir / stored_filename).resolve()

    # Path traversal guard
    if stored_path.parent != target_dir:
        raise IngestionError("Unsafe destination path rejected.")

    stored_path.write_bytes(data)
    sha256 = hashlib.sha256(data).hexdigest()

    return IngestedDocument(
        document_id=doc_id,
        stored_filename=stored_filename,
        stored_path=stored_path,
        original_filename=_sanitise_original_name(original_filename),
        mime_type=mime_type,
        size_bytes=len(data),
        sha256=sha256,
        page_count=page_count,
    )
