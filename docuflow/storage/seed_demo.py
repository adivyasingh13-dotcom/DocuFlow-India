"""Seed SQLite database with synthetic Purchase Orders for interactive demo & testing."""

from __future__ import annotations

from docuflow.schemas import POCreateRequest, POLineItemSchema
from docuflow.storage.database import get_session_factory, init_db
from docuflow.storage.repository import create_purchase_order, get_po_by_number
from docuflow.validation.rules import compute_gstin_check_char


def _gstin(state: str, pan: str) -> str:
    prefix = f"{state}{pan}1Z"
    return prefix + compute_gstin_check_char(prefix)


def seed_demo_pos() -> int:
    """Insert 4 synthetic purchase orders (idempotent). Returns count added."""
    init_db()
    factory = get_session_factory()
    db = factory()
    added = 0
    try:
        samples = [
            # Canonical hackathon demo PO (Office Chairs: 100 x ₹2,000 = ₹2,00,000)
            POCreateRequest(
                po_number="PO-2026-CHAIRS",
                supplier_name="Aarav Office Solutions Pvt Ltd",
                supplier_gstin=_gstin("27", "AABCA1234F"),
                buyer_name="BharatTech Enterprises Pvt Ltd",
                buyer_gstin=_gstin("29", "AABCB4321D"),
                po_date="2026-12-01",
                currency="INR",
                subtotal=200000.0,
                igst=36000.0,
                total=236000.0,
                line_items=[
                    POLineItemSchema(
                        description="Office Chairs",
                        hsn_sac="9401",
                        quantity=100,
                        unit_price=2000.0,
                        taxable_value=200000.0,
                        tax_rate_percent=18.0,
                        tax_amount=36000.0,
                    )
                ],
            ),
            POCreateRequest(
                po_number="PO-2026-1001",
                supplier_name="Sri Lakshmi Stationers & Printers",
                supplier_gstin=_gstin("33", "AAECS5678G"),
                buyer_name="BharatTech Enterprises Pvt Ltd",
                buyer_gstin=_gstin("33", "AABCB4321D"),
                po_date="2026-12-05",
                currency="INR",
                subtotal=24000.0,
                cgst=1440.0,
                sgst=1440.0,
                total=26880.0,
                line_items=[
                    POLineItemSchema(
                        description="A4 Copier Paper Ream (75 GSM)",
                        hsn_sac="4802",
                        quantity=100,
                        unit_price=240.0,
                        taxable_value=24000.0,
                        tax_rate_percent=12.0,
                        tax_amount=2880.0,
                    )
                ],
            ),
            POCreateRequest(
                po_number="PO-2026-1002",
                supplier_name="Deccan IT Peripherals Pvt Ltd",
                supplier_gstin=_gstin("36", "AABCD7890L"),
                buyer_name="IndusRetail Networks LLP",
                buyer_gstin=_gstin("36", "AABCI8765E"),
                po_date="2026-12-08",
                currency="INR",
                subtotal=64000.0,
                cgst=5760.0,
                sgst=5760.0,
                total=75520.0,
                line_items=[
                    POLineItemSchema(
                        description="Laser Printer Toner Cartridge",
                        hsn_sac="8443",
                        quantity=20,
                        unit_price=3200.0,
                        taxable_value=64000.0,
                        tax_rate_percent=18.0,
                        tax_amount=11520.0,
                    )
                ],
            ),
            POCreateRequest(
                po_number="PO-2026-1003",
                supplier_name="Rajputana Furniture Works",
                supplier_gstin=_gstin("08", "AABCR9900V"),
                buyer_name="Pragati Infra Systems Ltd",
                buyer_gstin=_gstin("07", "AABCP2109F"),
                po_date="2026-12-10",
                currency="INR",
                subtotal=85000.0,
                igst=15300.0,
                total=100300.0,
                line_items=[
                    POLineItemSchema(
                        description="Executive Workstation Desk",
                        hsn_sac="9403",
                        quantity=10,
                        unit_price=8500.0,
                        taxable_value=85000.0,
                        tax_rate_percent=18.0,
                        tax_amount=15300.0,
                    )
                ],
            ),
        ]
        for po in samples:
            if get_po_by_number(db, po.po_number) is None:
                create_purchase_order(db, po)
                added += 1
        return added
    finally:
        db.close()


if __name__ == "__main__":
    n = seed_demo_pos()
    print(f"Seeded {n} synthetic purchase order(s).")
