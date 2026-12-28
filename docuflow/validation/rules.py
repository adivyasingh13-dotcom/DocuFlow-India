"""Deterministic validation engine implementing Rules R1–R13 for Zero Silent Errors.

Design principle:
- NEVER ask the language model to do arithmetic, checksum validation, or PO matching.
- Every rule returns PASS, FAIL, or SKIPPED with a plain-English explanation.
- Monetary tolerance: ₹0.01 (configurable via config/gst.yaml).
- AUTO_APPROVED is granted ONLY when all required fields are present, no required field
  is ABSTAIN, no field in the document was unparseably corrupted, and zero rules FAIL.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Callable
from datetime import date, datetime
from typing import Any

from docuflow.config import load_gst_config
from docuflow.normalise.normaliser import is_abstain
from docuflow.schemas import (
    ABSTAIN_TOKEN,
    ApprovalStatus,
    InvoiceNormalised,
    POMatchReport,
    POMismatch,
    RuleOutcome,
    RuleResult,
)

_GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_GSTIN_REGEX = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")


def compute_gstin_check_char(first_14: str) -> str:
    """Compute the official Indian GSTIN mod-36 check character for the first 14 chars."""
    s = first_14.upper()
    if len(s) != 14 or any(c not in _GSTIN_CHARS for c in s):
        raise ValueError("GSTIN prefix must be exactly 14 alphanumeric uppercase characters.")
    total = 0
    for i, ch in enumerate(s):
        code_point = _GSTIN_CHARS.index(ch)
        factor = 2 if i % 2 == 1 else 1
        product = code_point * factor
        total += (product // 36) + (product % 36)
    check_idx = (36 - (total % 36)) % 36
    return _GSTIN_CHARS[check_idx]


def validate_gstin_format(gstin: str | None, valid_state_codes: dict[str, str] | None = None) -> tuple[bool, str]:
    """Validate Indian GSTIN 15-char format, state code 01–37, and check character."""
    if not gstin:
        return False, "GSTIN is missing."
    g = re.sub(r"[\s\-]+", "", gstin).upper()
    if len(g) != 15:
        return False, f"GSTIN '{g}' has length {len(g)}; expected exactly 15 characters."
    if not _GSTIN_REGEX.match(g):
        return False, f"GSTIN '{g}' does not match Indian PAN-embedded 15-character format."
    state_code = g[:2]
    allowed_codes = set(valid_state_codes.keys()) if valid_state_codes else {f"{i:02d}" for i in range(1, 38)}
    if state_code not in allowed_codes:
        return False, f"GSTIN state code '{state_code}' is not in valid range 01–37."
    expected_check = compute_gstin_check_char(g[:14])
    actual_check = g[14]
    if actual_check != expected_check:
        return (
            False,
            f"GSTIN check character mismatch for '{g}': expected '{expected_check}', found '{actual_check}'.",
        )
    return True, f"Valid GSTIN '{g}' (state code {state_code}, check character '{actual_check}' verified)."


def _approx_eq(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol + 1e-9


def _norm_desc(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-zA-Z0-9\u0900-\u097F\u0B80-\u0BFF\s]", " ", text or "")).strip().lower()


def _desc_similarity(a: str, b: str) -> float:
    na, nb = _norm_desc(a), _norm_desc(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def _get_po_attr(po: dict[str, Any], key: str, default: Any = None) -> Any:
    return po.get(key, default)


def match_invoice_to_po(
    inv: InvoiceNormalised,
    po: dict[str, Any] | None,
    tolerance: float = 0.01,
    desc_similarity_threshold: float = 0.72,
) -> POMatchReport:
    """Deterministically compare invoice fields against a stored purchase order.

    Compares:
    1. Supplier GSTIN
    2. PO number
    3. Item descriptions
    4. Quantities
    5. Unit prices
    6. Taxable values
    7. Tax calculations
    8. Grand total
    """
    if not inv.po_number or inv.po_number == ABSTAIN_TOKEN:
        return POMatchReport(
            po_number=inv.po_number,
            po_found=False,
            matched=False,
            summary="No readable PO number referenced on invoice.",
        )
    if po is None:
        return POMatchReport(
            po_number=inv.po_number,
            po_found=False,
            matched=False,
            mismatches=[
                POMismatch(
                    field="po_number",
                    expected="Existing purchase order",
                    actual=inv.po_number,
                    explanation=f"Referenced purchase order '{inv.po_number}' was not found in the PO database.",
                )
            ],
            summary=f"PO '{inv.po_number}' not found in database.",
        )

    mismatches: list[POMismatch] = []

    # 1. PO Number check
    po_num = str(_get_po_attr(po, "po_number", "")).strip()
    if po_num and inv.po_number.strip().upper() != po_num.upper():
        mismatches.append(
            POMismatch(
                field="po_number",
                expected=po_num,
                actual=inv.po_number,
                explanation=f"PO number differs. Expected '{po_num}', actual '{inv.po_number}'.",
            )
        )

    # 2. Supplier GSTIN check
    po_gstin = (_get_po_attr(po, "supplier_gstin") or "").strip().upper() or None
    inv_gstin = (inv.supplier_gstin or "").strip().upper() or None
    supplier_match: bool | None = None
    if po_gstin and inv_gstin:
        if inv_gstin == ABSTAIN_TOKEN:
            supplier_match = False
            mismatches.append(
                POMismatch(
                    field="supplier.gstin",
                    expected=po_gstin,
                    actual=ABSTAIN_TOKEN,
                    explanation="Supplier GSTIN on invoice is unreadable (ABSTAIN); cannot confirm match with PO.",
                )
            )
        elif po_gstin != inv_gstin:
            supplier_match = False
            mismatches.append(
                POMismatch(
                    field="supplier.gstin",
                    expected=po_gstin,
                    actual=inv_gstin,
                    explanation=f"Supplier GSTIN differs from PO. Expected '{po_gstin}', actual '{inv_gstin}'.",
                )
            )
        else:
            supplier_match = True
    elif po_gstin and not inv_gstin:
        supplier_match = False
        mismatches.append(
            POMismatch(
                field="supplier.gstin",
                expected=po_gstin,
                actual=None,
                explanation=f"Supplier GSTIN missing on invoice; PO expects '{po_gstin}'.",
            )
        )

    # 3-7. Line item matching (description, quantity, unit price, taxable value, tax amount)
    po_items: list[dict[str, Any]] = list(_get_po_attr(po, "line_items") or [])
    inv_items = inv.line_items
    used_po_indices: set[int] = set()

    for inv_idx, inv_item in enumerate(inv_items):
        # Match by best description similarity among unused PO lines, breaking ties by
        # quantity/unit_price/taxable_value proximity so duplicate descriptions pair cleanly.
        best_po_idx: int | None = None
        best_score: tuple[float, int, int, int] = (-1.0, -1, -1, -1)
        best_sim = -1.0
        for p_idx, po_item in enumerate(po_items):
            if p_idx in used_po_indices:
                continue
            sim = _desc_similarity(inv_item.description, str(po_item.get("description", "")))
            qty_ok = int(
                inv_item.quantity is not None
                and po_item.get("quantity") is not None
                and abs(inv_item.quantity - float(po_item["quantity"])) <= 1e-6
            )
            price_ok = int(
                inv_item.unit_price is not None
                and po_item.get("unit_price") is not None
                and abs(inv_item.unit_price - float(po_item["unit_price"])) <= 0.01
            )
            taxable_ok = int(
                inv_item.taxable_value is not None
                and po_item.get("taxable_value") is not None
                and abs(inv_item.taxable_value - float(po_item["taxable_value"])) <= 0.01
            )
            score = (round(sim, 4), qty_ok + price_ok + taxable_ok, qty_ok, price_ok)
            if score > best_score:
                best_score = score
                best_sim = sim
                best_po_idx = p_idx

        if best_po_idx is None:
            mismatches.append(
                POMismatch(
                    field="line_items",
                    line_index=inv_idx,
                    description=inv_item.description,
                    expected="Item listed on PO",
                    actual=inv_item.description,
                    explanation=f"Extra invoice line item '{inv_item.description}' does not exist on PO '{po_num}'.",
                )
            )
            continue

        po_item = po_items[best_po_idx]
        used_po_indices.add(best_po_idx)
        po_desc = str(po_item.get("description", ""))

        # Description mismatch
        if best_sim < desc_similarity_threshold:
            mismatches.append(
                POMismatch(
                    field="description",
                    line_index=inv_idx,
                    description=inv_item.description,
                    expected=po_desc,
                    actual=inv_item.description,
                    explanation=(
                        f"Line {inv_idx + 1} item description differs from PO "
                        f"(similarity {best_sim:.2f}). Expected '{po_desc}', actual '{inv_item.description}'."
                    ),
                )
            )

        # Quantity mismatch
        po_qty = float(po_item["quantity"]) if po_item.get("quantity") is not None else None
        if po_qty is not None:
            if inv_item.quantity is None:
                mismatches.append(
                    POMismatch(
                        field="quantity",
                        line_index=inv_idx,
                        description=inv_item.description or po_desc,
                        expected=po_qty,
                        actual=ABSTAIN_TOKEN if "quantity" in inv_item.abstained_fields else None,
                        explanation=f"Quantity missing or unreadable for '{po_desc}'. Expected {po_qty:g}.",
                    )
                )
            elif not _approx_eq(inv_item.quantity, po_qty, tolerance):
                diff = round(inv_item.quantity - po_qty, 4)
                mismatches.append(
                    POMismatch(
                        field="quantity",
                        line_index=inv_idx,
                        description=inv_item.description or po_desc,
                        expected=po_qty,
                        actual=inv_item.quantity,
                        difference=diff,
                        explanation=(
                            f"Quantity differs for '{po_desc}'. "
                            f"Expected: {po_qty:g}, Actual: {inv_item.quantity:g}, Difference: {diff:+g} units."
                        ),
                    )
                )

        # Unit price mismatch
        po_price = float(po_item["unit_price"]) if po_item.get("unit_price") is not None else None
        if po_price is not None:
            if inv_item.unit_price is None:
                mismatches.append(
                    POMismatch(
                        field="unit_price",
                        line_index=inv_idx,
                        description=inv_item.description or po_desc,
                        expected=po_price,
                        actual=ABSTAIN_TOKEN if "unit_price" in inv_item.abstained_fields else None,
                        explanation=f"Unit price missing or unreadable for '{po_desc}'. Expected ₹{po_price:,.2f}.",
                    )
                )
            elif not _approx_eq(inv_item.unit_price, po_price, tolerance):
                diff = round(inv_item.unit_price - po_price, 2)
                mismatches.append(
                    POMismatch(
                        field="unit_price",
                        line_index=inv_idx,
                        description=inv_item.description or po_desc,
                        expected=po_price,
                        actual=inv_item.unit_price,
                        difference=diff,
                        explanation=(
                            f"Unit price differs for '{po_desc}'. "
                            f"Expected: ₹{po_price:,.2f}, Actual: ₹{inv_item.unit_price:,.2f}, Difference: ₹{diff:+,.2f}."
                        ),
                    )
                )

        # Taxable value mismatch
        po_taxable = po_item.get("taxable_value")
        if po_taxable is None and po_qty is not None and po_price is not None:
            po_taxable = round(po_qty * po_price, 2)
        if po_taxable is not None and inv_item.taxable_value is not None:
            po_tv = float(po_taxable)
            if not _approx_eq(inv_item.taxable_value, po_tv, tolerance):
                diff = round(inv_item.taxable_value - po_tv, 2)
                mismatches.append(
                    POMismatch(
                        field="taxable_value",
                        line_index=inv_idx,
                        description=inv_item.description or po_desc,
                        expected=po_tv,
                        actual=inv_item.taxable_value,
                        difference=diff,
                        explanation=(
                            f"Taxable value differs for '{po_desc}'. "
                            f"Expected: ₹{po_tv:,.2f}, Actual: ₹{inv_item.taxable_value:,.2f}, Difference: ₹{diff:+,.2f}."
                        ),
                    )
                )

        # Tax calculation mismatch
        po_tax_amt = po_item.get("tax_amount")
        po_rate = po_item.get("tax_rate_percent")
        if po_tax_amt is None and po_taxable is not None and po_rate is not None:
            po_tax_amt = round(float(po_taxable) * float(po_rate) / 100.0, 2)
        if po_tax_amt is not None and inv_item.tax_amount is not None:
            po_ta = float(po_tax_amt)
            if not _approx_eq(inv_item.tax_amount, po_ta, tolerance):
                diff = round(inv_item.tax_amount - po_ta, 2)
                mismatches.append(
                    POMismatch(
                        field="tax_amount",
                        line_index=inv_idx,
                        description=inv_item.description or po_desc,
                        expected=po_ta,
                        actual=inv_item.tax_amount,
                        difference=diff,
                        explanation=(
                            f"Tax amount differs for '{po_desc}'. "
                            f"Expected: ₹{po_ta:,.2f}, Actual: ₹{inv_item.tax_amount:,.2f}, Difference: ₹{diff:+,.2f}."
                        ),
                    )
                )

    # Check missing PO line items not present on invoice
    for p_idx, po_item in enumerate(po_items):
        if p_idx not in used_po_indices:
            po_desc = str(po_item.get("description", ""))
            mismatches.append(
                POMismatch(
                    field="line_items",
                    description=po_desc,
                    expected=f"{po_desc} (qty {po_item.get('quantity')})",
                    actual="Missing from invoice",
                    explanation=f"PO line item '{po_desc}' is missing from the invoice.",
                )
            )

    # 8. Grand total comparison
    po_total_raw = _get_po_attr(po, "total")
    total_match: bool | None = None
    if po_total_raw is not None:
        po_total = float(po_total_raw)
        if inv.total is None:
            total_match = False
            mismatches.append(
                POMismatch(
                    field="total",
                    expected=po_total,
                    actual=ABSTAIN_TOKEN if "total" in inv.abstained_fields else None,
                    explanation=f"Invoice total missing or unreadable; PO total is ₹{po_total:,.2f}.",
                )
            )
        elif not _approx_eq(inv.total, po_total, tolerance):
            total_match = False
            diff = round(inv.total - po_total, 2)
            mismatches.append(
                POMismatch(
                    field="total",
                    expected=po_total,
                    actual=inv.total,
                    difference=diff,
                    explanation=(
                        f"Grand total differs from PO. "
                        f"Expected: ₹{po_total:,.2f}, Actual: ₹{inv.total:,.2f}, Difference: ₹{diff:+,.2f}."
                    ),
                )
            )
        else:
            total_match = True

    matched = len(mismatches) == 0
    if matched:
        summary = f"Invoice matches PO '{po_num}' across supplier GSTIN, line items, taxes, and grand total (tolerance ₹{tolerance:.2f})."
    else:
        summary = f"Detected {len(mismatches)} discrepancy(ies) against PO '{po_num}'."

    return POMatchReport(
        po_number=po_num or inv.po_number,
        po_found=True,
        matched=matched,
        supplier_gstin_match=supplier_match,
        total_match=total_match,
        mismatches=mismatches,
        summary=summary,
    )


def validate_invoice(
    inv: InvoiceNormalised,
    *,
    po_lookup: Callable[[str], dict[str, Any] | None] | None = None,
    duplicate_lookup: Callable[[str, str], str | None] | None = None,
    gst_config: dict[str, Any] | None = None,
    reference_date: date | None = None,
    current_document_id: str | None = None,
) -> tuple[list[RuleResult], POMatchReport | None, ApprovalStatus]:
    """Execute deterministic validation rules R1–R13 and compute approval decision."""
    cfg = gst_config or load_gst_config()
    tol = float(cfg.get("tolerance_inr", 0.01))
    allowed_rates = {round(float(r), 4) for r in cfg.get("allowed_gst_rates", [])}
    valid_states = dict(cfg.get("valid_state_codes", {}))
    min_cutoff_str = str(cfg.get("date_min_cutoff", "2017-07-01"))
    min_cutoff = datetime.strptime(min_cutoff_str, "%Y-%m-%d").date()
    today = reference_date or date.today()

    results: list[RuleResult] = []

    # R1: Quantity × unit price ≈ taxable value
    if not inv.line_items:
        results.append(
            RuleResult(
                rule_id="R1",
                name="Line Taxable Value Check",
                outcome=RuleOutcome.SKIPPED,
                explanation="No line items extracted; cannot verify quantity × unit price.",
            )
        )
    else:
        r1_issues: list[str] = []
        r1_checked = 0
        r1_first_diff: float | None = None
        for idx, item in enumerate(inv.line_items):
            if item.quantity is None or item.unit_price is None or item.taxable_value is None:
                continue
            r1_checked += 1
            expected = round(item.quantity * item.unit_price, 2)
            diff = round(item.taxable_value - expected, 2)
            if not _approx_eq(item.taxable_value, expected, tol):
                if r1_first_diff is None:
                    r1_first_diff = diff
                r1_issues.append(
                    f"Line {idx + 1} ('{item.description}'): {item.quantity:g} × ₹{item.unit_price:,.2f} = "
                    f"₹{expected:,.2f}, but taxable value is ₹{item.taxable_value:,.2f} (diff ₹{diff:+,.2f})."
                )
        if r1_checked == 0:
            results.append(
                RuleResult(
                    rule_id="R1",
                    name="Line Taxable Value Check",
                    outcome=RuleOutcome.SKIPPED,
                    explanation="Line items lack complete quantity, unit price, or taxable value fields.",
                )
            )
        elif r1_issues:
            results.append(
                RuleResult(
                    rule_id="R1",
                    name="Line Taxable Value Check",
                    outcome=RuleOutcome.FAIL,
                    explanation=" ".join(r1_issues),
                    difference=r1_first_diff,
                    details={"issues": r1_issues},
                )
            )
        else:
            results.append(
                RuleResult(
                    rule_id="R1",
                    name="Line Taxable Value Check",
                    outcome=RuleOutcome.PASS,
                    explanation=f"All {r1_checked} line item(s) satisfy quantity × unit price = taxable value within ₹{tol:.2f}.",
                )
            )

    # R2: Taxable value × tax rate% ≈ tax amount
    if not inv.line_items:
        results.append(
            RuleResult(
                rule_id="R2",
                name="Line Tax Calculation Check",
                outcome=RuleOutcome.SKIPPED,
                explanation="No line items extracted; cannot verify line-level tax calculations.",
            )
        )
    else:
        r2_issues: list[str] = []
        r2_checked = 0
        r2_first_diff: float | None = None
        for idx, item in enumerate(inv.line_items):
            if item.taxable_value is None or item.tax_rate_percent is None or item.tax_amount is None:
                continue
            r2_checked += 1
            expected = round(item.taxable_value * (item.tax_rate_percent / 100.0), 2)
            diff = round(item.tax_amount - expected, 2)
            if not _approx_eq(item.tax_amount, expected, tol):
                if r2_first_diff is None:
                    r2_first_diff = diff
                r2_issues.append(
                    f"Line {idx + 1} ('{item.description}'): ₹{item.taxable_value:,.2f} × {item.tax_rate_percent:g}% = "
                    f"₹{expected:,.2f}, but tax amount is ₹{item.tax_amount:,.2f} (diff ₹{diff:+,.2f})."
                )
        if r2_checked == 0:
            results.append(
                RuleResult(
                    rule_id="R2",
                    name="Line Tax Calculation Check",
                    outcome=RuleOutcome.SKIPPED,
                    explanation="Line items lack complete taxable value, tax rate, or tax amount fields.",
                )
            )
        elif r2_issues:
            results.append(
                RuleResult(
                    rule_id="R2",
                    name="Line Tax Calculation Check",
                    outcome=RuleOutcome.FAIL,
                    explanation=" ".join(r2_issues),
                    difference=r2_first_diff,
                    details={"issues": r2_issues},
                )
            )
        else:
            results.append(
                RuleResult(
                    rule_id="R2",
                    name="Line Tax Calculation Check",
                    outcome=RuleOutcome.PASS,
                    explanation=f"All {r2_checked} line item(s) satisfy taxable value × tax rate = tax amount within ₹{tol:.2f}.",
                )
            )

    # R3: Sum of taxable values ≈ subtotal
    taxable_vals = [it.taxable_value for it in inv.line_items if it.taxable_value is not None]
    if not inv.line_items or inv.subtotal is None or len(taxable_vals) != len(inv.line_items):
        results.append(
            RuleResult(
                rule_id="R3",
                name="Subtotal Reconciliation",
                outcome=RuleOutcome.SKIPPED,
                explanation="Cannot reconcile subtotal because line taxable values or subtotal are missing/incomplete.",
            )
        )
    else:
        sum_taxable = round(sum(taxable_vals), 2)
        diff = round(inv.subtotal - sum_taxable, 2)
        if _approx_eq(inv.subtotal, sum_taxable, tol):
            results.append(
                RuleResult(
                    rule_id="R3",
                    name="Subtotal Reconciliation",
                    outcome=RuleOutcome.PASS,
                    explanation=f"Sum of line taxable values (₹{sum_taxable:,.2f}) matches subtotal (₹{inv.subtotal:,.2f}).",
                    expected=sum_taxable,
                    actual=inv.subtotal,
                    difference=diff,
                )
            )
        else:
            results.append(
                RuleResult(
                    rule_id="R3",
                    name="Subtotal Reconciliation",
                    outcome=RuleOutcome.FAIL,
                    explanation=(
                        f"Subtotal mismatch. Sum of line taxable values is ₹{sum_taxable:,.2f}, "
                        f"but printed subtotal is ₹{inv.subtotal:,.2f} (diff ₹{diff:+,.2f})."
                    ),
                    expected=sum_taxable,
                    actual=inv.subtotal,
                    difference=diff,
                )
            )

    # R4: CGST + SGST (or IGST) ≈ total tax from line items
    tax_vals = [it.tax_amount for it in inv.line_items if it.tax_amount is not None]
    has_split = (inv.cgst is not None and inv.cgst > 0) or (inv.sgst is not None and inv.sgst > 0)
    has_igst = inv.igst is not None and inv.igst > 0
    has_any_header_tax = any(v is not None for v in (inv.cgst, inv.sgst, inv.igst))
    if not inv.line_items or len(tax_vals) != len(inv.line_items) or not has_any_header_tax:
        results.append(
            RuleResult(
                rule_id="R4",
                name="GST Tax Total Reconciliation",
                outcome=RuleOutcome.SKIPPED,
                explanation="Line-level tax amounts or header GST totals (CGST/SGST/IGST) are missing.",
            )
        )
    elif has_split and has_igst:
        results.append(
            RuleResult(
                rule_id="R4",
                name="GST Tax Total Reconciliation",
                outcome=RuleOutcome.FAIL,
                explanation=(
                    f"Invoice declares both intra-state GST (CGST ₹{inv.cgst or 0:,.2f} + SGST ₹{inv.sgst or 0:,.2f}) "
                    f"and inter-state IGST (₹{inv.igst or 0:,.2f}) simultaneously."
                ),
            )
        )
    else:
        header_tax = round((inv.igst or 0.0) if has_igst else ((inv.cgst or 0.0) + (inv.sgst or 0.0)), 2)
        line_tax_sum = round(sum(tax_vals), 2)
        diff = round(header_tax - line_tax_sum, 2)
        tax_label = "IGST" if has_igst else "CGST + SGST"
        if _approx_eq(header_tax, line_tax_sum, tol):
            results.append(
                RuleResult(
                    rule_id="R4",
                    name="GST Tax Total Reconciliation",
                    outcome=RuleOutcome.PASS,
                    explanation=f"Header {tax_label} (₹{header_tax:,.2f}) matches sum of line taxes (₹{line_tax_sum:,.2f}).",
                    expected=line_tax_sum,
                    actual=header_tax,
                    difference=diff,
                )
            )
        else:
            results.append(
                RuleResult(
                    rule_id="R4",
                    name="GST Tax Total Reconciliation",
                    outcome=RuleOutcome.FAIL,
                    explanation=(
                        f"Tax total mismatch. Line taxes sum to ₹{line_tax_sum:,.2f}, "
                        f"but header {tax_label} is ₹{header_tax:,.2f} (diff ₹{diff:+,.2f})."
                    ),
                    expected=line_tax_sum,
                    actual=header_tax,
                    difference=diff,
                )
            )

    # R5: Subtotal + total tax ≈ invoice total
    if inv.subtotal is None or inv.total is None:
        results.append(
            RuleResult(
                rule_id="R5",
                name="Grand Total Reconciliation",
                outcome=RuleOutcome.SKIPPED,
                explanation="Subtotal or grand total is missing; cannot verify subtotal + tax = total.",
            )
        )
    else:
        total_tax: float | None = None
        if any(v is not None for v in (inv.cgst, inv.sgst, inv.igst)):
            total_tax = round((inv.cgst or 0.0) + (inv.sgst or 0.0) + (inv.igst or 0.0), 2)
        elif tax_vals and len(tax_vals) == len(inv.line_items):
            total_tax = round(sum(tax_vals), 2)

        if total_tax is None:
            results.append(
                RuleResult(
                    rule_id="R5",
                    name="Grand Total Reconciliation",
                    outcome=RuleOutcome.SKIPPED,
                    explanation="Total tax amount could not be determined from header or line items.",
                )
            )
        else:
            expected_total = round(inv.subtotal + total_tax, 2)
            diff = round(inv.total - expected_total, 2)
            if _approx_eq(inv.total, expected_total, tol):
                results.append(
                    RuleResult(
                        rule_id="R5",
                        name="Grand Total Reconciliation",
                        outcome=RuleOutcome.PASS,
                        explanation=(
                            f"Subtotal (₹{inv.subtotal:,.2f}) + Total Tax (₹{total_tax:,.2f}) = "
                            f"₹{expected_total:,.2f}, matching grand total (₹{inv.total:,.2f})."
                        ),
                        expected=expected_total,
                        actual=inv.total,
                        difference=diff,
                    )
                )
            else:
                results.append(
                    RuleResult(
                        rule_id="R5",
                        name="Grand Total Reconciliation",
                        outcome=RuleOutcome.FAIL,
                        explanation=(
                            f"Grand total mismatch. Expected subtotal + tax = ₹{expected_total:,.2f}, "
                            f"but printed total is ₹{inv.total:,.2f} (diff ₹{diff:+,.2f})."
                        ),
                        expected=expected_total,
                        actual=inv.total,
                        difference=diff,
                    )
                )

    # R6: Tax rates belong to allowed GST slab set in config/gst.yaml
    rates_present = [(idx, it.tax_rate_percent) for idx, it in enumerate(inv.line_items) if it.tax_rate_percent is not None]
    if not rates_present:
        results.append(
            RuleResult(
                rule_id="R6",
                name="Allowed GST Rate Check",
                outcome=RuleOutcome.SKIPPED,
                explanation="No line-item GST tax rates available to verify.",
            )
        )
    else:
        invalid_rates = [
            f"Line {idx + 1}: {rate:g}%"
            for idx, rate in rates_present
            if round(float(rate), 4) not in allowed_rates
        ]
        if invalid_rates:
            results.append(
                RuleResult(
                    rule_id="R6",
                    name="Allowed GST Rate Check",
                    outcome=RuleOutcome.FAIL,
                    explanation=(
                        f"Non-standard GST rate(s) detected: {', '.join(invalid_rates)}. "
                        f"Allowed rates in config/gst.yaml: {sorted(allowed_rates)}."
                    ),
                    details={"invalid_rates": invalid_rates},
                )
            )
        else:
            unique_rates = sorted({rate for _, rate in rates_present})
            results.append(
                RuleResult(
                    rule_id="R6",
                    name="Allowed GST Rate Check",
                    outcome=RuleOutcome.PASS,
                    explanation=f"All tax rates ({unique_rates}) belong to the configured GST slab table.",
                )
            )

    # R7: Invoice date parses, not in future, not before cutoff
    if inv.invoice_date is None:
        raw_hint = f" (raw value: {inv.invoice_date_raw!r})" if inv.invoice_date_raw else ""
        results.append(
            RuleResult(
                rule_id="R7",
                name="Invoice Date Validity",
                outcome=RuleOutcome.FAIL if inv.invoice_date_raw else RuleOutcome.SKIPPED,
                explanation=(
                    f"Invoice date could not be parsed{raw_hint}."
                    if inv.invoice_date_raw
                    else "Invoice date is missing."
                ),
            )
        )
    elif inv.invoice_date == ABSTAIN_TOKEN:
        results.append(
            RuleResult(
                rule_id="R7",
                name="Invoice Date Validity",
                outcome=RuleOutcome.FAIL,
                explanation="Invoice date was marked ABSTAIN (unreadable or uncertain).",
            )
        )
    else:
        try:
            inv_dt = datetime.strptime(inv.invoice_date, "%Y-%m-%d").date()
            if inv_dt > today:
                results.append(
                    RuleResult(
                        rule_id="R7",
                        name="Invoice Date Validity",
                        outcome=RuleOutcome.FAIL,
                        explanation=f"Invoice date {inv_dt.isoformat()} is in the future (today is {today.isoformat()}).",
                        actual=inv_dt.isoformat(),
                    )
                )
            elif inv_dt < min_cutoff:
                results.append(
                    RuleResult(
                        rule_id="R7",
                        name="Invoice Date Validity",
                        outcome=RuleOutcome.FAIL,
                        explanation=f"Invoice date {inv_dt.isoformat()} precedes configured GST cutoff {min_cutoff.isoformat()}.",
                        actual=inv_dt.isoformat(),
                    )
                )
            else:
                results.append(
                    RuleResult(
                        rule_id="R7",
                        name="Invoice Date Validity",
                        outcome=RuleOutcome.PASS,
                        explanation=f"Invoice date {inv_dt.isoformat()} is valid (between {min_cutoff.isoformat()} and {today.isoformat()}).",
                        actual=inv_dt.isoformat(),
                    )
                )
        except ValueError:
            results.append(
                RuleResult(
                    rule_id="R7",
                    name="Invoice Date Validity",
                    outcome=RuleOutcome.FAIL,
                    explanation=f"Normalised invoice date '{inv.invoice_date}' is invalid.",
                    actual=inv.invoice_date,
                )
            )

    # R8: GSTIN format validation (15-char, state code 01–37, check character)
    gstin_checks: list[tuple[str, str | None]] = [
        ("Supplier", inv.supplier_gstin),
        ("Buyer", inv.buyer_gstin),
    ]
    present_gstins = [(label, val) for label, val in gstin_checks if val is not None]
    if not present_gstins:
        results.append(
            RuleResult(
                rule_id="R8",
                name="GSTIN Format & Checksum",
                outcome=RuleOutcome.SKIPPED,
                explanation="No supplier or buyer GSTIN extracted to validate.",
            )
        )
    else:
        r8_failures: list[str] = []
        r8_passes: list[str] = []
        for label, val in present_gstins:
            if val == ABSTAIN_TOKEN:
                r8_failures.append(f"{label} GSTIN marked ABSTAIN (unreadable).")
                continue
            ok, msg = validate_gstin_format(val, valid_state_codes=valid_states)
            if ok:
                r8_passes.append(f"{label}: {msg}")
            else:
                r8_failures.append(f"{label}: {msg}")
        if r8_failures:
            results.append(
                RuleResult(
                    rule_id="R8",
                    name="GSTIN Format & Checksum",
                    outcome=RuleOutcome.FAIL,
                    explanation=" ".join(r8_failures),
                    details={"failures": r8_failures, "passes": r8_passes},
                )
            )
        else:
            results.append(
                RuleResult(
                    rule_id="R8",
                    name="GSTIN Format & Checksum",
                    outcome=RuleOutcome.PASS,
                    explanation=" ".join(r8_passes),
                )
            )

    # R9: Duplicate detection (supplier GSTIN + invoice number among approved invoices)
    if (
        duplicate_lookup is None
        or not inv.supplier_gstin
        or not inv.invoice_number
        or inv.supplier_gstin == ABSTAIN_TOKEN
        or inv.invoice_number == ABSTAIN_TOKEN
    ):
        results.append(
            RuleResult(
                rule_id="R9",
                name="Duplicate Invoice Check",
                outcome=RuleOutcome.SKIPPED,
                explanation="Duplicate lookup unavailable or supplier GSTIN / invoice number missing.",
            )
        )
    else:
        existing_id = duplicate_lookup(inv.supplier_gstin, inv.invoice_number)
        if existing_id and existing_id != current_document_id:
            results.append(
                RuleResult(
                    rule_id="R9",
                    name="Duplicate Invoice Check",
                    outcome=RuleOutcome.FAIL,
                    explanation=(
                        f"Duplicate invoice detected: invoice '{inv.invoice_number}' from supplier "
                        f"'{inv.supplier_gstin}' is already approved (document ID: {existing_id})."
                    ),
                    details={"duplicate_document_id": existing_id},
                )
            )
        else:
            results.append(
                RuleResult(
                    rule_id="R9",
                    name="Duplicate Invoice Check",
                    outcome=RuleOutcome.PASS,
                    explanation=f"No prior approved invoice found for '{inv.supplier_gstin}' / '{inv.invoice_number}'.",
                )
            )

    # R10, R11, R12: Purchase Order Existence, Line/Total Matching, Supplier GSTIN Matching
    po_record: dict[str, Any] | None = None
    po_report: POMatchReport | None = None

    if not inv.po_number:
        for rid, name in (
            ("R10", "Purchase Order Existence"),
            ("R11", "PO Quantities, Prices & Totals Match"),
            ("R12", "PO Supplier GSTIN Match"),
        ):
            results.append(
                RuleResult(
                    rule_id=rid,
                    name=name,
                    outcome=RuleOutcome.SKIPPED,
                    explanation="Invoice does not reference a purchase order number.",
                )
            )
    elif inv.po_number == ABSTAIN_TOKEN:
        results.append(
            RuleResult(
                rule_id="R10",
                name="Purchase Order Existence",
                outcome=RuleOutcome.FAIL,
                explanation="Referenced PO number was marked ABSTAIN (unreadable).",
            )
        )
        results.append(
            RuleResult(
                rule_id="R11",
                name="PO Quantities, Prices & Totals Match",
                outcome=RuleOutcome.SKIPPED,
                explanation="Skipped because PO number is unreadable.",
            )
        )
        results.append(
            RuleResult(
                rule_id="R12",
                name="PO Supplier GSTIN Match",
                outcome=RuleOutcome.SKIPPED,
                explanation="Skipped because PO number is unreadable.",
            )
        )
    elif po_lookup is None:
        for rid, name in (
            ("R10", "Purchase Order Existence"),
            ("R11", "PO Quantities, Prices & Totals Match"),
            ("R12", "PO Supplier GSTIN Match"),
        ):
            results.append(
                RuleResult(
                    rule_id=rid,
                    name=name,
                    outcome=RuleOutcome.SKIPPED,
                    explanation="Purchase order database lookup not configured.",
                )
            )
    else:
        po_record = po_lookup(inv.po_number)
        po_report = match_invoice_to_po(inv, po_record, tolerance=tol)

        # R10
        if po_record is None:
            results.append(
                RuleResult(
                    rule_id="R10",
                    name="Purchase Order Existence",
                    outcome=RuleOutcome.FAIL,
                    explanation=f"Referenced purchase order '{inv.po_number}' does not exist in the PO database.",
                    actual=inv.po_number,
                )
            )
            results.append(
                RuleResult(
                    rule_id="R11",
                    name="PO Quantities, Prices & Totals Match",
                    outcome=RuleOutcome.SKIPPED,
                    explanation=f"Skipped because PO '{inv.po_number}' was not found.",
                )
            )
            results.append(
                RuleResult(
                    rule_id="R12",
                    name="PO Supplier GSTIN Match",
                    outcome=RuleOutcome.SKIPPED,
                    explanation=f"Skipped because PO '{inv.po_number}' was not found.",
                )
            )
        else:
            results.append(
                RuleResult(
                    rule_id="R10",
                    name="Purchase Order Existence",
                    outcome=RuleOutcome.PASS,
                    explanation=f"Purchase order '{inv.po_number}' found in database.",
                    actual=inv.po_number,
                )
            )

            # R11: Quantities, prices, descriptions, taxable values, taxes, totals
            non_gstin_mismatches = [m for m in po_report.mismatches if m.field != "supplier.gstin"]
            if non_gstin_mismatches:
                results.append(
                    RuleResult(
                        rule_id="R11",
                        name="PO Quantities, Prices & Totals Match",
                        outcome=RuleOutcome.FAIL,
                        explanation=" | ".join(m.explanation for m in non_gstin_mismatches),
                        details={"mismatches": [m.model_dump() for m in non_gstin_mismatches]},
                    )
                )
            else:
                results.append(
                    RuleResult(
                        rule_id="R11",
                        name="PO Quantities, Prices & Totals Match",
                        outcome=RuleOutcome.PASS,
                        explanation=(
                            f"All line items, quantities, unit prices, taxes, and grand total match "
                            f"PO '{inv.po_number}' within ₹{tol:.2f}."
                        ),
                    )
                )

            # R12: Supplier GSTIN matches PO supplier
            gstin_mismatches = [m for m in po_report.mismatches if m.field == "supplier.gstin"]
            po_sup_gstin = po_record.get("supplier_gstin")
            if not po_sup_gstin:
                results.append(
                    RuleResult(
                        rule_id="R12",
                        name="PO Supplier GSTIN Match",
                        outcome=RuleOutcome.SKIPPED,
                        explanation=f"PO '{inv.po_number}' has no supplier GSTIN on record.",
                    )
                )
            elif gstin_mismatches:
                results.append(
                    RuleResult(
                        rule_id="R12",
                        name="PO Supplier GSTIN Match",
                        outcome=RuleOutcome.FAIL,
                        explanation=" | ".join(m.explanation for m in gstin_mismatches),
                        expected=po_sup_gstin,
                        actual=inv.supplier_gstin,
                    )
                )
            else:
                results.append(
                    RuleResult(
                        rule_id="R12",
                        name="PO Supplier GSTIN Match",
                        outcome=RuleOutcome.PASS,
                        explanation=f"Invoice supplier GSTIN '{inv.supplier_gstin}' matches PO supplier GSTIN.",
                        expected=po_sup_gstin,
                        actual=inv.supplier_gstin,
                    )
                )

    # R13: Required fields present (invoice_number, invoice_date, supplier_name, total)
    required_checks = [
        ("invoice_number", inv.invoice_number),
        ("invoice_date", inv.invoice_date),
        ("supplier.name", inv.supplier_name),
        ("total", inv.total),
    ]
    missing_or_abstained: list[str] = []
    for fname, val in required_checks:
        if val is None or (isinstance(val, str) and (not val.strip() or is_abstain(val))):
            missing_or_abstained.append(fname)
    if missing_or_abstained:
        results.append(
            RuleResult(
                rule_id="R13",
                name="Required Fields Presence",
                outcome=RuleOutcome.FAIL,
                explanation=(
                    f"Required field(s) missing or abstained: {', '.join(missing_or_abstained)}."
                ),
                details={"missing": missing_or_abstained},
            )
        )
    else:
        results.append(
            RuleResult(
                rule_id="R13",
                name="Required Fields Presence",
                outcome=RuleOutcome.PASS,
                explanation="All required fields (invoice number, invoice date, supplier name, total) are present and readable.",
            )
        )

    status = decide_approval_status(inv, results)
    return results, po_report, status


def decide_approval_status(inv: InvoiceNormalised, results: list[RuleResult]) -> ApprovalStatus:
    """Strict Zero-Silent-Errors approval gate.

    AUTO_APPROVED ONLY when:
    - All required fields are present and not abstained (R13 PASS)
    - Zero fields anywhere in the invoice are marked ABSTAIN
    - Zero numeric/date parse warnings were triggered during normalisation
    - Zero validation rules returned FAIL
    """
    required_keys = {"invoice_number", "invoice_date", "supplier.name", "total"}
    if any(f in required_keys for f in inv.abstained_fields):
        return ApprovalStatus.NEEDS_REVIEW
    if inv.abstained_fields:
        return ApprovalStatus.NEEDS_REVIEW
    if inv.parse_warnings:
        return ApprovalStatus.NEEDS_REVIEW
    if any(r.outcome == RuleOutcome.FAIL for r in results):
        return ApprovalStatus.NEEDS_REVIEW
    r13 = next((r for r in results if r.rule_id == "R13"), None)
    if r13 is None or r13.outcome != RuleOutcome.PASS:
        return ApprovalStatus.NEEDS_REVIEW
    return ApprovalStatus.AUTO_APPROVED
