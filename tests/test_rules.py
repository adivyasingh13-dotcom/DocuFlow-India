"""Positive and negative unit tests for every validation rule R1–R13 and PO matching."""

from __future__ import annotations

import copy
from datetime import date

from docuflow.normalise.normaliser import normalise_invoice
from docuflow.schemas import ApprovalStatus, RuleOutcome
from docuflow.validation.rules import compute_gstin_check_char, validate_gstin_format, validate_invoice

REF_DATE = date(2026, 12, 27)


def _valid_gstin(state: str = "27", pan: str = "AABCA1234F", entity: str = "1") -> str:
    prefix = f"{state}{pan}{entity}Z"
    return prefix + compute_gstin_check_char(prefix)


SUP_GSTIN = _valid_gstin("27", "AABCA1234F")
BUY_GSTIN = _valid_gstin("29", "AABCB4321D")


def _base_invoice() -> dict:
    return {
        "invoice_number": "INV/2026/0001",
        "invoice_date": "15/12/2026",
        "supplier": {"name": "Aarav Office Solutions Pvt Ltd", "gstin": SUP_GSTIN},
        "buyer": {"name": "BharatTech Enterprises Pvt Ltd", "gstin": BUY_GSTIN},
        "po_number": "PO-2026-CHAIRS",
        "line_items": [
            {
                "description": "Office Chairs",
                "hsn_sac": "9401",
                "quantity": 100,
                "unit_price": 2000.0,
                "taxable_value": 200000.0,
                "tax_rate_percent": 18.0,
                "tax_amount": 36000.0,
            }
        ],
        "subtotal": 200000.0,
        "cgst": 0.0,
        "sgst": 0.0,
        "igst": 36000.0,
        "total": 236000.0,
        "currency": "INR",
        "page_numbers_used": [1],
    }


def _base_po() -> dict:
    return {
        "po_number": "PO-2026-CHAIRS",
        "supplier_name": "Aarav Office Solutions Pvt Ltd",
        "supplier_gstin": SUP_GSTIN,
        "subtotal": 200000.0,
        "cgst": 0.0,
        "sgst": 0.0,
        "igst": 36000.0,
        "total": 236000.0,
        "line_items": [
            {
                "description": "Office Chairs",
                "hsn_sac": "9401",
                "quantity": 100.0,
                "unit_price": 2000.0,
                "taxable_value": 200000.0,
                "tax_rate_percent": 18.0,
                "tax_amount": 36000.0,
            }
        ],
    }


def _rule_map(results):
    return {r.rule_id: r for r in results}


def test_all_rules_pass_auto_approved():
    inv = normalise_invoice(_base_invoice())
    po = _base_po()
    res, po_rep, status = validate_invoice(
        inv,
        po_lookup=lambda n: po if n == "PO-2026-CHAIRS" else None,
        duplicate_lookup=lambda g, i: None,
        reference_date=REF_DATE,
    )
    assert status == ApprovalStatus.AUTO_APPROVED
    assert po_rep is not None and po_rep.matched is True
    for r in res:
        assert r.outcome == RuleOutcome.PASS, f"{r.rule_id} failed: {r.explanation}"


def test_r1_line_taxable_mismatch():
    data = _base_invoice()
    data["line_items"][0]["taxable_value"] = 205000.0
    res, _, status = validate_invoice(normalise_invoice(data), reference_date=REF_DATE)
    assert _rule_map(res)["R1"].outcome == RuleOutcome.FAIL
    assert status == ApprovalStatus.NEEDS_REVIEW


def test_r2_line_tax_mismatch():
    data = _base_invoice()
    data["line_items"][0]["tax_amount"] = 30000.0
    res, _, status = validate_invoice(normalise_invoice(data), reference_date=REF_DATE)
    assert _rule_map(res)["R2"].outcome == RuleOutcome.FAIL
    assert status == ApprovalStatus.NEEDS_REVIEW


def test_r3_subtotal_mismatch():
    data = _base_invoice()
    data["subtotal"] = 199000.0
    res, _, status = validate_invoice(normalise_invoice(data), reference_date=REF_DATE)
    assert _rule_map(res)["R3"].outcome == RuleOutcome.FAIL
    assert status == ApprovalStatus.NEEDS_REVIEW


def test_r4_tax_total_mismatch_and_split_plus_igst():
    data = _base_invoice()
    data["igst"] = 35000.0
    res, _, _ = validate_invoice(normalise_invoice(data), reference_date=REF_DATE)
    assert _rule_map(res)["R4"].outcome == RuleOutcome.FAIL

    data2 = _base_invoice()
    data2["cgst"] = 18000.0
    data2["sgst"] = 18000.0
    data2["igst"] = 36000.0
    res2, _, _ = validate_invoice(normalise_invoice(data2), reference_date=REF_DATE)
    assert _rule_map(res2)["R4"].outcome == RuleOutcome.FAIL


def test_r5_grand_total_mismatch():
    data = _base_invoice()
    data["total"] = 236005.0
    res, _, status = validate_invoice(normalise_invoice(data), reference_date=REF_DATE)
    assert _rule_map(res)["R5"].outcome == RuleOutcome.FAIL
    assert status == ApprovalStatus.NEEDS_REVIEW


def test_r6_invalid_gst_rate():
    data = _base_invoice()
    data["line_items"][0]["tax_rate_percent"] = 17.0
    data["line_items"][0]["tax_amount"] = 34000.0
    data["igst"] = 34000.0
    data["total"] = 234000.0
    res, _, status = validate_invoice(normalise_invoice(data), reference_date=REF_DATE)
    assert _rule_map(res)["R6"].outcome == RuleOutcome.FAIL
    assert status == ApprovalStatus.NEEDS_REVIEW


def test_r7_future_and_prec_cutoff_dates():
    fut = _base_invoice()
    fut["invoice_date"] = "01/05/2027"
    res, _, status = validate_invoice(normalise_invoice(fut), reference_date=REF_DATE)
    assert _rule_map(res)["R7"].outcome == RuleOutcome.FAIL
    assert status == ApprovalStatus.NEEDS_REVIEW

    old = _base_invoice()
    old["invoice_date"] = "01/01/2015"
    res2, _, _ = validate_invoice(normalise_invoice(old), reference_date=REF_DATE)
    assert _rule_map(res2)["R7"].outcome == RuleOutcome.FAIL


def test_r8_gstin_checksum_and_state_code():
    ok, _ = validate_gstin_format(SUP_GSTIN)
    assert ok is True

    bad_check = SUP_GSTIN[:-1] + ("A" if SUP_GSTIN[-1] != "A" else "B")
    ok2, msg2 = validate_gstin_format(bad_check)
    assert ok2 is False and "check character" in msg2.lower()

    bad_state = "99" + SUP_GSTIN[2:]
    ok3, msg3 = validate_gstin_format(bad_state)
    assert ok3 is False and "state code" in msg3.lower()

    data = _base_invoice()
    data["supplier"]["gstin"] = bad_check
    res, _, status = validate_invoice(normalise_invoice(data), reference_date=REF_DATE)
    assert _rule_map(res)["R8"].outcome == RuleOutcome.FAIL
    assert status == ApprovalStatus.NEEDS_REVIEW


def test_r9_duplicate_invoice_detection():
    inv = normalise_invoice(_base_invoice())
    res, _, status = validate_invoice(
        inv,
        duplicate_lookup=lambda g, i: "existing-doc-123",
        reference_date=REF_DATE,
    )
    assert _rule_map(res)["R9"].outcome == RuleOutcome.FAIL
    assert status == ApprovalStatus.NEEDS_REVIEW


def test_r10_missing_po():
    inv = normalise_invoice(_base_invoice())
    res, po_rep, status = validate_invoice(
        inv,
        po_lookup=lambda n: None,
        reference_date=REF_DATE,
    )
    assert _rule_map(res)["R10"].outcome == RuleOutcome.FAIL
    assert po_rep is not None and po_rep.po_found is False
    assert status == ApprovalStatus.NEEDS_REVIEW


def test_r11_canonical_office_chairs_quantity_mismatch():
    """Exact prompt scenario: PO qty 100 @ ₹2,000 vs Invoice qty 120 @ ₹2,000."""
    data = _base_invoice()
    data["line_items"][0]["quantity"] = 120
    data["line_items"][0]["taxable_value"] = 240000.0
    data["line_items"][0]["tax_amount"] = 43200.0
    data["subtotal"] = 240000.0
    data["igst"] = 43200.0
    data["total"] = 283200.0

    po = _base_po()
    res, po_rep, status = validate_invoice(
        normalise_invoice(data),
        po_lookup=lambda n: po,
        reference_date=REF_DATE,
    )
    rm = _rule_map(res)
    assert rm["R1"].outcome == RuleOutcome.PASS
    assert rm["R5"].outcome == RuleOutcome.PASS
    assert rm["R11"].outcome == RuleOutcome.FAIL
    assert status == ApprovalStatus.NEEDS_REVIEW
    assert po_rep is not None and po_rep.matched is False
    qty_mismatch = next(m for m in po_rep.mismatches if m.field == "quantity")
    assert qty_mismatch.expected == 100.0
    assert qty_mismatch.actual == 120.0
    assert qty_mismatch.difference == 20.0
    assert "Expected: 100, Actual: 120, Difference: +20 units" in qty_mismatch.explanation


def test_r12_po_supplier_gstin_mismatch():
    po = copy.deepcopy(_base_po())
    po["supplier_gstin"] = _valid_gstin("33", "AAECS5678G")
    res, _, status = validate_invoice(
        normalise_invoice(_base_invoice()),
        po_lookup=lambda n: po,
        reference_date=REF_DATE,
    )
    assert _rule_map(res)["R12"].outcome == RuleOutcome.FAIL
    assert status == ApprovalStatus.NEEDS_REVIEW


def test_r13_required_fields_and_abstain():
    missing = _base_invoice()
    missing["invoice_number"] = None
    res, _, status = validate_invoice(normalise_invoice(missing), reference_date=REF_DATE)
    assert _rule_map(res)["R13"].outcome == RuleOutcome.FAIL
    assert status == ApprovalStatus.NEEDS_REVIEW

    abstained = _base_invoice()
    abstained["total"] = "ABSTAIN"
    res2, _, status2 = validate_invoice(normalise_invoice(abstained), reference_date=REF_DATE)
    assert _rule_map(res2)["R13"].outcome == RuleOutcome.FAIL
    assert status2 == ApprovalStatus.NEEDS_REVIEW
