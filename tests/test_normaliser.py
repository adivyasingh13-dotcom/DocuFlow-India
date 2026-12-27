"""Unit tests for Indian invoice normalisation."""

from __future__ import annotations

from docuflow.normalise.normaliser import (
    normalise_currency,
    normalise_date,
    normalise_gstin,
    normalise_invoice,
    normalise_number,
)


def test_normalise_indian_number_formats():
    assert normalise_number("1,23,456.00") == (123456.0, False, None)
    assert normalise_number("₹ 2,00,000/-") == (200000.0, False, None)
    assert normalise_number("Rs. 12,34,567.89") == (1234567.89, False, None)
    assert normalise_number("18%") == (18.0, False, None)
    assert normalise_number("100 units") == (100.0, False, None)
    assert normalise_number("(1,500.50)") == (-1500.5, False, None)
    assert normalise_number("ABSTAIN") == (None, True, None)
    assert normalise_number(None) == (None, False, None)


def test_normalise_number_invalid_warns():
    val, ab, warn = normalise_number("twelve thousand")
    assert val is None
    assert ab is False
    assert warn is not None


def test_normalise_date_variants():
    assert normalise_date("27/12/2026") == ("2026-12-27", False, None)
    assert normalise_date("05-01-2026") == ("2026-01-05", False, None)
    assert normalise_date("15 Aug 2026") == ("2026-08-15", False, None)
    assert normalise_date("1st Sept 2026") == ("2026-09-01", False, None)
    assert normalise_date("2026-12-20") == ("2026-12-20", False, None)
    assert normalise_date("ABSTAIN") == ("ABSTAIN", True, None)
    val, ab, warn = normalise_date("not-a-date")
    assert val is None and not ab and warn is not None


def test_normalise_gstin_and_currency():
    assert normalise_gstin("27 aabca-1234 f 1 z 5") == ("27AABCA1234F1Z5", False, None)
    assert normalise_gstin("ABSTAIN") == ("ABSTAIN", True, None)
    assert normalise_currency("₹") == ("INR", False, None)
    assert normalise_currency("Rs.") == ("INR", False, None)


def test_normalise_invoice_preserves_audit_changes():
    raw = {
        "invoice_number": "INV/001",
        "invoice_date": "15/12/2026",
        "supplier": {"name": "Aarav Office Solutions", "gstin": "27 aabca1234f1z5"},
        "buyer": {"name": "BharatTech", "gstin": None},
        "po_number": "PO-2026-01",
        "line_items": [
            {
                "description": "Office Chairs",
                "hsn_sac": "9401",
                "quantity": "100",
                "unit_price": "₹2,000.00",
                "taxable_value": "2,00,000.00",
                "tax_rate_percent": "18%",
                "tax_amount": "36,000.00",
            }
        ],
        "subtotal": "2,00,000.00",
        "cgst": "18,000.00",
        "sgst": "18,000.00",
        "igst": "0",
        "total": "ABSTAIN",
        "currency": "₹",
        "page_numbers_used": [1],
    }
    norm = normalise_invoice(raw)
    assert norm.invoice_date == "2026-12-15"
    assert norm.line_items[0].taxable_value == 200000.0
    assert norm.subtotal == 200000.0
    assert norm.currency == "INR"
    assert "total" in norm.abstained_fields
    assert norm.audit_changes["subtotal"]["raw"] == "2,00,000.00"
    assert norm.audit_changes["subtotal"]["normalised"] == 200000.0
