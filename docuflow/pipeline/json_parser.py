"""Strict JSON extraction parser with single repair-prompt retry."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from docuflow.models.patram_client import DocumentReader
from docuflow.schemas import InvoiceExtractionRaw

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


@dataclass
class ParseResult:
    success: bool
    raw_dict: dict[str, Any] | None
    parsed: InvoiceExtractionRaw | None
    attempts: int
    raw_text: str
    error: str | None = None


def _extract_json_candidate(text: str) -> str:
    stripped = (text or "").strip()
    if not stripped:
        return ""
    fence_match = _FENCE_RE.search(stripped)
    if fence_match:
        stripped = fence_match.group(1).strip()

    # Locate outermost JSON object braces
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return stripped[start : end + 1]
    return stripped


def try_parse_invoice_json(text: str) -> tuple[dict[str, Any] | None, InvoiceExtractionRaw | None, str | None]:
    """Attempt to parse text strictly as InvoiceExtractionRaw JSON."""
    candidate = _extract_json_candidate(text)
    if not candidate:
        return None, None, "Empty model response."
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return None, None, f"Invalid JSON: {exc}"
    if not isinstance(data, dict):
        return None, None, f"Expected JSON object at root, got {type(data).__name__}."
    try:
        model = InvoiceExtractionRaw.model_validate(data)
        return data, model, None
    except Exception as exc:
        return data, None, f"Schema validation error: {exc}"


def parse_with_single_repair(
    reader: DocumentReader,
    initial_text: str,
    repair_prompt_template: str,
) -> ParseResult:
    """Parse initial Patram response; if invalid, retry once using repair_json_v1.txt."""
    data, model, err = try_parse_invoice_json(initial_text)
    if model is not None:
        return ParseResult(
            success=True,
            raw_dict=data,
            parsed=model,
            attempts=1,
            raw_text=initial_text,
        )

    # Single repair retry
    try:
        repair_resp = reader.repair_json(initial_text, repair_prompt_template)
        repaired_text = repair_resp.text
    except Exception as repair_exc:
        return ParseResult(
            success=False,
            raw_dict=None,
            parsed=None,
            attempts=2,
            raw_text=initial_text,
            error=f"Initial parse failed ({err}); repair call failed ({repair_exc}).",
        )

    data2, model2, err2 = try_parse_invoice_json(repaired_text)
    if model2 is not None:
        return ParseResult(
            success=True,
            raw_dict=data2,
            parsed=model2,
            attempts=2,
            raw_text=repaired_text,
        )

    return ParseResult(
        success=False,
        raw_dict=None,
        parsed=None,
        attempts=2,
        raw_text=repaired_text,
        error=f"Initial parse failed ({err}); repair parse failed ({err2}).",
    )
