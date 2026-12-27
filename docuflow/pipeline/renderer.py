"""PDF and image page renderer using pypdfium2 (with PyMuPDF fallback when absent)."""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image, ImageOps

logger = logging.getLogger(__name__)


def _normalise_image(img: Image.Image, max_side: int = 2048) -> Image.Image:
    """Apply EXIF orientation correction, convert to RGB, and clamp excessive resolution."""
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    longest = max(w, h)
    if longest > max_side:
        scale = max_side / float(longest)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    return img


def render_document_pages(
    file_path: Path,
    mime_type: str,
    dpi: int = 200,
    max_pages: int = 5,
    max_side: int = 2048,
) -> list[Image.Image]:
    """Render PDF or image document into normalised RGB PIL images."""
    if mime_type in {"image/png", "image/jpeg"}:
        with Image.open(file_path) as raw:
            return [_normalise_image(raw.copy(), max_side=max_side)]

    if mime_type != "application/pdf":
        raise ValueError(f"Unsupported MIME type for rendering: {mime_type!r}")

    scale = dpi / 72.0

    # Primary renderer: pypdfium2
    try:
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(str(file_path))
        try:
            images: list[Image.Image] = []
            for idx in range(min(len(doc), max_pages)):
                page = doc[idx]
                try:
                    bitmap = page.render(scale=scale)
                    pil_img = bitmap.to_pil()
                    images.append(_normalise_image(pil_img, max_side=max_side))
                finally:
                    page.close()
            return images
        finally:
            doc.close()
    except ImportError:
        logger.warning("pypdfium2 not installed; falling back to PyMuPDF (fitz) for PDF rendering.")

    import fitz  # PyMuPDF fallback

    doc = fitz.open(str(file_path))
    try:
        images = []
        mat = fitz.Matrix(scale, scale)
        for idx in range(min(doc.page_count, max_pages)):
            page = doc.load_page(idx)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            pil_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            images.append(_normalise_image(pil_img, max_side=max_side))
        return images
    finally:
        doc.close()
