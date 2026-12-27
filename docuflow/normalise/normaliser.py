"""Normalisation for Indian number formats, dates, GSTINs, currencies, and ABSTAIN tokens.

Always preserves original raw extracted values inside `audit_changes` for full auditability.
Never fabricates missing values or converts ABSTAIN into a guessed number.
"""

from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from docuflow.schemas import (
    ABSTAIN_TOKEN,
    InvoiceExtractionRaw,
    InvoiceNormalised,
    LineItemNormalised,
)

_ABSTAIN_MARKERS = {"abstain", "<abstain>", "[abstain]", "unreadable", "illegible", "uncertain"}

_CURRENCY_PREFIX_RE = re.compile(
    r"(?i)(?:₹|rs\.?|inr|rupees?|\$|usd|eur|€|/-\s*$|\s+only\s*$)"
)
_NUMBER_CLEAN_RE = re.compile(r"[^0-9.\-]")
_PERCENT_RE = re.compile(r"%")

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%d.%m.%Y",
    "%d/%m/%y",
    "%d-%m-%y",
    "%d.%m.%y",
    "%d %b %Y",
    "%d %B %Y",
    "%d-%b-%Y",
    "%d-%B-%Y",
    "%b %d, %Y",
    "%B %d, %Y",
    "%Y/%m/%d",
)


def is_abstain(value: Any) -> bool:
    """Return True if a value represents an explicit model abstention."""
    if not isinstance(value, str):
        return False
    cleaned = value.strip().lower()
    return cleaned == ABSTAIN_TOKEN.lower() or cleaned in _ABSTAIN_MARKERS


def normalise_text(value: Any) -> tuple[str | None, bool, str | None]:
    """Normalise a string field. Returns (normalised_value, abstained, warning)."""
    if value is None:
        return None, False, None
    s = str(value).strip()
    if not s or s.lower() in {"null", "none", "n/a", "na"}:
        return None, False, None
    if is_abstain(s):
        return ABSTAIN_TOKEN, True, None
    # Collapse repeated whitespace while preserving Indic scripts & punctuation
    norm = re.sub(r"\s+", " ", s)
    return norm, False, None


def normalise_number(value: Any) -> tuple[float | None, bool, str | None]:
    """Convert Indian / international formatted numbers into float.

    Examples:
        "1,23,456.00" -> 123456.0
        "₹ 2,00,000/-" -> 200000.0
        "18%" -> 18.0
        "ABSTAIN" -> (None, True, None)
        None -> (None, False, None)
    """
    if value is None:
        return None, False, None
    if isinstance(value, bool):
        return None, False, f"Boolean value {value!r} cannot be normalised as a number."
    if isinstance(value, (int, float)):
        if value != value:  # NaN
            return None, False, "NaN value encountered."
        return round(float(value), 4), False, None

    raw_str = str(value).strip()
    if not raw_str or raw_str.lower() in {"null", "none", "n/a", "na", "-"}:
        return None, False, None
    if is_abstain(raw_str):
        return None, True, None

    cleaned = _CURRENCY_PREFIX_RE.sub("", raw_str)
    cleaned = _PERCENT_RE.sub("", cleaned)
    # Remove trailing /- if still present
    cleaned = re.sub(r"/-$", "", cleaned.strip())
    # Remove spaces and commas (handles both Indian 1,23,456.78 and US 123,456.78)
    cleaned = cleaned.replace(",", "").replace(" ", "")
    # Strip unit suffixes like "units", "nos", "pcs", "kg", "hrs", "ea"
    cleaned = re.sub(r"(?i)(?:units?|nos\.?|pcs\.?|pieces?|kgs?|g|ltrs?|hrs?|ea|boxes?|sets?)$", "", cleaned).strip()

    # Check negative parentheses e.g. (1,234.00)
    is_neg = False
    if cleaned.startswith("(") and cleaned.endswith(")"):
        is_neg = True
        cleaned = cleaned[1:-1]

    # Ensure there are no remaining unexpected alpha chars
    if re.search(r"[a-zA-Z]", cleaned):
        return None, False, f"Could not parse numeric value: {raw_str!r}"

    # Handle multiple dots gracefully by rejecting ambiguous numbers
    cleaned = _NUMBER_CLEAN_RE.sub("", cleaned)
    if not cleaned or cleaned in {"-", ".", "-."}:
        return None, False, f"Could not parse numeric value: {raw_str!r}"
    if cleaned.count(".") > 1:
        return None, False, f"Ambiguous decimal format: {raw_str!r}"

    try:
        dec = Decimal(cleaned)
        if is_neg:
            dec = -dec
        return round(float(dec), 4), False, None
    except InvalidOperation:
        return None, False, f"Invalid numeric literal: {raw_str!r}"


def normalise_date(value: Any) -> tuple[str | None, bool, str | None]:
    """Parse DD/MM/YYYY and recognised Indian invoice date variants into ISO YYYY-MM-DD."""
    if value is None:
        return None, False, None
    raw_str = str(value).strip()
    if not raw_str or raw_str.lower() in {"null", "none", "n/a", "na"}:
        return None, False, None
    if is_abstain(raw_str):
        return ABSTAIN_TOKEN, True, None

    # Clean ordinal suffixes (1st, 2nd, 3rd, 4th)
    cleaned = re.sub(r"(\d+)(?:st|nd|rd|th)\b", r"\1", raw_str, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Fix Sept -> Sep
    cleaned = re.sub(r"\bSept\b", "Sep", cleaned, flags=re.IGNORECASE)

    for fmt in _DATE_FORMATS:
        try:
            dt = datetime.strptime(cleaned, fmt)
            return dt.strftime("%Y-%m-%d"), False, None
        except ValueError:
            continue

    return None, False, f"Unrecognised date format: {raw_str!r}"


def normalise_gstin(value: Any) -> tuple[str | None, bool, str | None]:
    """Uppercase and strip spaces/hyphens from a GSTIN while preserving ABSTAIN."""
    if value is None:
        return None, False, None
    raw_str = str(value).strip()
    if not raw_str or raw_str.lower() in {"null", "none", "n/a", "na"}:
        return None, False, None
    if is_abstain(raw_str):
        return ABSTAIN_TOKEN, True, None
    norm = re.sub(r"[\s\-]+", "", raw_str).upper()
    return norm, False, None


def normalise_currency(value: Any) -> tuple[str | None, bool, str | None]:
    if value is None:
        return None, False, None
    raw_str = str(value).strip()
    if not raw_str or raw_str.lower() in {"null", "none"}:
        return None, False, None
    if is_abstain(raw_str):
        return ABSTAIN_TOKEN, True, None
    low = raw_str.lower()
    if low in {"₹", "rs", "rs.", "inr", "rupee", "rupees", "indian rupee", "indian rupees"}:
        return "INR", False, None
    if low in {"$", "usd"}:
        return "USD", False, None
    if low in {"€", "eur"}:
        return "EUR", False, None
    return raw_str.upper(), False, None


def _record_change(audit: dict[str, dict[str, Any]], key: str, raw_val: Any, norm_val: Any) -> None:
    if raw_val is not None and str(raw_val) != str(norm_val):
        audit[key] = {"raw": raw_val, "normalised": norm_val}


def normalise_invoice(raw: InvoiceExtractionRaw | dict[str, Any]) -> InvoiceNormalised:
    """Convert raw extracted invoice JSON into a strictly normalised structure with audit log."""
    if isinstance(raw, dict):
        raw_obj = InvoiceExtractionRaw.model_validate(raw)
    else:
        raw_obj = raw

    abstained: list[str] = []
    warnings: list[str] = []
    audit: dict[str, dict[str, Any]] = {}

    inv_no, ab, w = normalise_text(raw_obj.invoice_number)
    if ab:
        abstained.append("invoice_number")
    if w:
        warnings.append(f"invoice_number: {w}")
    _record_change(audit, "invoice_number", raw_obj.invoice_number, inv_no)

    inv_date, ab, w = normalise_date(raw_obj.invoice_date)
    if ab:
        abstained.append("invoice_date")
    if w:
        warnings.append(f"invoice_date: {w}")
    _record_change(audit, "invoice_date", raw_obj.invoice_date, inv_date)

    sup_name, ab, w = normalise_text(raw_obj.supplier.name if raw_obj.supplier else None)
    if ab:
        abstained.append("supplier.name")
    if w:
        warnings.append(f"supplier.name: {w}")

    sup_gstin, ab, w = normalise_gstin(raw_obj.supplier.gstin if raw_obj.supplier else None)
    if ab:
        abstained.append("supplier.gstin")
    if w:
        warnings.append(f"supplier.gstin: {w}")
    _record_change(audit, "supplier.gstin", raw_obj.supplier.gstin if raw_obj.supplier else None, sup_gstin)

    buy_name, ab, w = normalise_text(raw_obj.buyer.name if raw_obj.buyer else None)
    if ab:
        abstained.append("buyer.name")
    if w:
        warnings.append(f"buyer.name: {w}")

    buy_gstin, ab, w = normalise_gstin(raw_obj.buyer.gstin if raw_obj.buyer else None)
    if ab:
        abstained.append("buyer.gstin")
    if w:
        warnings.append(f"buyer.gstin: {w}")
    _record_change(audit, "buyer.gstin", raw_obj.buyer.gstin if raw_obj.buyer else None, buy_gstin)

    po_no, ab, w = normalise_text(raw_obj.po_number)
    if ab:
        abstained.append("po_number")
    if w:
        warnings.append(f"po_number: {w}")
    _record_change(audit, "po_number", raw_obj.po_number, po_no)

    currency, ab, w = normalise_currency(raw_obj.currency)
    if ab:
        abstained.append("currency")
    if w:
        warnings.append(f"currency: {w}")
    _record_change(audit, "currency", raw_obj.currency, currency)

    def _num(field: str, val: Any) -> float | None:
        n, is_ab, warn = normalise_number(val)
        if is_ab:
            abstained.append(field)
        if warn:
            warnings.append(f"{field}: {warn}")
        _record_change(audit, field, val, n)
        return n

    subtotal = _num("subtotal", raw_obj.subtotal)
    cgst = _num("cgst", raw_obj.cgst)
    sgst = _num("sgst", raw_obj.sgst)
    igst = _num("igst", raw_obj.igst)
    total = _num("total", raw_obj.total)

    norm_items: list[LineItemNormalised] = []
    for idx, item in enumerate(raw_obj.line_items):
        item_ab: list[str] = []
        desc, d_ab, d_w = normalise_text(item.description)
        if d_ab:
            item_ab.append("description")
            abstained.append(f"line_items[{idx}].description")
        if d_w:
            warnings.append(f"line_items[{idx}].description: {d_w}")

        hsn, h_ab, h_w = normalise_text(item.hsn_sac)
        if h_ab:
            item_ab.append("hsn_sac")
            abstained.append(f"line_items[{idx}].hsn_sac")
        if h_w:
            warnings.append(f"line_items[{idx}].hsn_sac: {h_w}")

        qty, q_ab, q_w = normalise_number(item.quantity)
        if q_ab:
            item_ab.append("quantity")
            abstained.append(f"line_items[{idx}].quantity")
        if q_w:
            warnings.append(f"line_items[{idx}].quantity: {q_w}")
        _record_change(audit, f"line_items[{idx}].quantity", item.quantity, qty)

        price, p_ab, p_w = normalise_number(item.unit_price)
        if p_ab:
            item_ab.append("unit_price")
            abstained.append(f"line_items[{idx}].unit_price")
        if p_w:
            warnings.append(f"line_items[{idx}].unit_price: {p_w}")
        _record_change(audit, f"line_items[{idx}].unit_price", item.unit_price, price)

        taxable, t_ab, t_w = normalise_number(item.taxable_value)
        if t_ab:
            item_ab.append("taxable_value")
            abstained.append(f"line_items[{idx}].taxable_value")
        if t_w:
            warnings.append(f"line_items[{idx}].taxable_value: {t_w}")
        _record_change(audit, f"line_items[{idx}].taxable_value", item.taxable_value, taxable)

        rate, r_ab, r_w = normalise_number(item.tax_rate_percent)
        if r_ab:
            item_ab.append("tax_rate_percent")
            abstained.append(f"line_items[{idx}].tax_rate_percent")
        if r_w:
            warnings.append(f"line_items[{idx}].tax_rate_percent: {r_w}")
        _record_change(audit, f"line_items[{idx}].tax_rate_percent", item.tax_rate_percent, rate)

        tax_amt, ta_ab, ta_w = normalise_number(item.tax_amount)
        if ta_ab:
            item_ab.append("tax_amount")
            abstained.append(f"line_items[{idx}].tax_amount")
        if ta_w:
            warnings.append(f"line_items[{idx}].tax_amount: {ta_w}")
        _record_change(audit, f"line_items[{idx}].tax_amount", item.tax_amount, tax_amt)

        norm_items.append(
            LineItemNormalised(
                description=desc or "",
                hsn_sac=hsn,
                quantity=qty,
                unit_price=price,
                taxable_value=taxable,
                tax_rate_percent=rate,
                tax_amount=tax_amt,
                abstained_fields=item_ab,
            )
        )

    return InvoiceNormalised(
        invoice_number=inv_no,
        invoice_date=inv_date,
        invoice_date_raw=str(raw_obj.invoice_date) if raw_obj.invoice_date is not None else None,
        supplier_name=sup_name,
        supplier_gstin=sup_gstin,
        buyer_name=buy_name,
        buyer_gstin=buy_gstin,
        po_number=po_no,
        line_items=norm_items,
        subtotal=subtotal,
        cgst=cgst,
        sgst=sgst,
        igst=igst,
        total=total,
        currency=currency,
        page_numbers_used=list(raw_obj.page_numbers_used or []),
        abstained_fields=abstained,
        parse_warnings=warnings,
        audit_changes=audit,
    )
