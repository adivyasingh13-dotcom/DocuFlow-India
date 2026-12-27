"""Generate a reproducible synthetic Indian GST invoice dataset with planted errors and degradations.

Features:
- Fixed seed (default: 20261228) for full reproducibility.
- Separate `dev/` and held-out `test/` splits (default: 100 dev + 120 test = 220 docs).
- Three visually distinct invoice templates (classic, modern, compact).
- Mixed-script / transliterated Indian supplier names and realistic HSN/SAC catalog.
- 1–15 line items, GST slabs (0%, 5%, 12%, 18%, 28%), CGST+SGST & IGST.
- Linked POs (stored in purchase_orders.json) and unlinked invoices.
- Realistic degradations: ±5° rotation, blur, JPEG compression, low resolution,
  stamp/signature overlays, and cropped fields.
- Planted known errors spanning R1–R13 plus unreadable/ABSTAIN fields.
- ZERO real personal or financial data.
"""

from __future__ import annotations

import argparse
import io
import json
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from docuflow.validation.rules import compute_gstin_check_char

# Synthetic suppliers (mixed transliterated + regional style, valid state codes)
SUPPLIERS = [
    ("Aarav Office Solutions Pvt Ltd", "27", "AABCA1234F"),
    ("Sri Lakshmi Stationers & Printers", "33", "AAECS5678G"),
    ("Narmada Electricals & Cables LLP", "24", "AABFN9012H"),
    ("Shree Ganesh Traders (श्री गणेश ट्रेडर्स)", "27", "AABCS3456K"),
    ("Deccan IT Peripherals Pvt Ltd", "36", "AABCD7890L"),
    ("Vindhya Logistics & Packaging", "09", "AABCV2345M"),
    ("Kaveri Precision Tools Pvt Ltd", "29", "AABCK6789N"),
    ("Bharat Steel & Hardware Corp", "07", "AABCB1122P"),
    ("Hooghly Paper Mills Pvt Ltd", "19", "AABCH3344Q"),
    ("Malabar Spices & Pantry Supplies", "32", "AABCM5566R"),
    ("Surya Solar Components LLP", "24", "AABCS7788T"),
    ("Rajputana Furniture Works (राजपूताना फर्नीचर)", "08", "AABCR9900V"),
]

BUYERS = [
    ("BharatTech Enterprises Pvt Ltd", "29", "AABCB4321D"),
    ("IndusRetail Networks LLP", "27", "AABCI8765E"),
    ("Pragati Infra Systems Ltd", "07", "AABCP2109F"),
]

CATALOG = [
    ("Office Chairs (Ergonomic Mesh)", "9401", 2000.0, 18.0),
    ("Executive Workstation Desk", "9403", 8500.0, 18.0),
    ("A4 Copier Paper Ream (75 GSM)", "4802", 240.0, 12.0),
    ("Laser Printer Toner Cartridge", "8443", 3200.0, 18.0),
    ("LED Panel Light 36W", "9405", 650.0, 12.0),
    ("Cat6 Ethernet Cable Box (305m)", "8544", 5400.0, 18.0),
    ("UPS Battery 12V 42Ah", "8507", 4800.0, 28.0),
    ("Thermal Receipt Paper Rolls", "4811", 45.0, 12.0),
    ("Biometric Attendance Terminal", "8471", 7200.0, 18.0),
    ("Whiteboard Magnetic 4x6 ft", "9610", 2900.0, 18.0),
    ("Cotton Handloom Uniform Shirt", "6205", 520.0, 5.0),
    ("Fresh Tea & Pantry Kit", "0902", 180.0, 5.0),
    ("Printed Training Manuals (Set)", "4901", 150.0, 0.0),
    ("Split Air Conditioner 1.5 Ton", "8415", 34500.0, 28.0),
    ("Steel Storage Almirah 6ft", "9403", 11200.0, 18.0),
]

TEMPLATES = ("classic_blue", "modern_emerald", "compact_slate")

ERROR_TYPES = (
    "none",
    "line_total_error",
    "tax_error",
    "subtotal_error",
    "grand_total_error",
    "invalid_gst_rate",
    "future_date",
    "invalid_gstin",
    "duplicate_invoice",
    "missing_po",
    "po_quantity_mismatch",
    "po_price_mismatch",
    "po_total_mismatch",
    "po_supplier_gstin_mismatch",
    "missing_required_field",
    "unreadable_field",
)

DEGRADATIONS = ("clean", "rotate", "blur", "jpeg_low", "low_res", "stamp", "cropped")


def _make_valid_gstin(state_code: str, pan: str, entity_num: str = "1") -> str:
    prefix = f"{state_code}{pan}{entity_num}Z".upper()
    chk = compute_gstin_check_char(prefix)
    return f"{prefix}{chk}"


def _format_inr(amount: float) -> str:
    """Format float in Indian numbering style: 123456.00 -> 1,23,456.00."""
    neg = amount < 0
    s = f"{abs(amount):.2f}"
    whole, frac = s.split(".")
    if len(whole) > 3:
        last3 = whole[-3:]
        rest = whole[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        groups.reverse()
        whole = ",".join(groups) + "," + last3
    return f"{'-' if neg else ''}{whole}.{frac}"


def _load_fonts() -> dict[str, ImageFont.ImageFont]:
    """Load clean system TrueType fonts with safe fallback to default bitmap font."""
    candidates = [
        ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
        ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/segoeuib.ttf"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ]
    for reg_path, bold_path in candidates:
        if Path(reg_path).exists():
            b_path = bold_path if Path(bold_path).exists() else reg_path
            return {
                "title": ImageFont.truetype(b_path, 30),
                "h2": ImageFont.truetype(b_path, 18),
                "body": ImageFont.truetype(reg_path, 15),
                "body_b": ImageFont.truetype(b_path, 15),
                "small": ImageFont.truetype(reg_path, 13),
                "stamp": ImageFont.truetype(b_path, 34),
            }
    default = ImageFont.load_default()
    return {k: default for k in ("title", "h2", "body", "body_b", "small", "stamp")}


def _strip_non_latin_if_needed(text: str) -> str:
    """Keep ASCII-safe transliteration on fallback fonts so Pillow never draws missing boxes."""
    return text.encode("latin-1", errors="ignore").decode("latin-1").strip() or text


def render_invoice_image(
    record: dict[str, Any],
    template: str,
    degradation: str,
    rng: random.Random,
    fonts: dict[str, ImageFont.ImageFont],
) -> Image.Image:
    """Render a realistic synthetic GST invoice image using one of 3 visual templates."""
    n_items = len(record["line_items"])
    width = 1240
    height = max(1450, 920 + n_items * 46)
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    if template == "classic_blue":
        accent = (24, 58, 118)
        tint = (236, 242, 252)
    elif template == "modern_emerald":
        accent = (16, 108, 84)
        tint = (234, 248, 243)
    else:
        accent = (55, 65, 81)
        tint = (243, 244, 246)

    # Header bar
    draw.rectangle([0, 0, width, 130], fill=accent)
    draw.text((50, 32), "TAX INVOICE", fill="white", font=fonts["title"])
    draw.text((50, 76), "Original for Recipient  |  GST Compliant Synthetic Sample", fill=(220, 230, 245), font=fonts["small"])

    inv_no_str = str(record["invoice_number"] or "")
    inv_dt_str = str(record["invoice_date_display"] or "")
    po_str = str(record["po_number"] or "N/A")
    draw.text((width - 420, 28), f"Invoice No: {inv_no_str}", fill="white", font=fonts["body_b"])
    draw.text((width - 420, 56), f"Date: {inv_dt_str}", fill="white", font=fonts["body"])
    draw.text((width - 420, 84), f"PO Ref: {po_str}", fill="white", font=fonts["body"])

    # Supplier / Buyer boxes
    draw.rectangle([50, 165, 600, 315], fill=tint, outline=accent, width=2)
    draw.text((68, 178), "SUPPLIER DETAILS", fill=accent, font=fonts["h2"])
    sup_name = _strip_non_latin_if_needed(record["supplier"]["name"] or "")
    draw.text((68, 212), sup_name[:46], fill=(20, 20, 20), font=fonts["body_b"])
    draw.text((68, 242), f"GSTIN: {record['supplier']['gstin'] or ''}", fill=(30, 30, 30), font=fonts["body"])
    draw.text((68, 272), "Place of Supply: India (Synthetic)", fill=(70, 70, 70), font=fonts["small"])

    draw.rectangle([640, 165, width - 50, 315], fill=(252, 252, 252), outline=(180, 185, 195), width=2)
    draw.text((658, 178), "BUYER / BILL TO", fill=accent, font=fonts["h2"])
    buy_name = _strip_non_latin_if_needed(record["buyer"]["name"] or "")
    draw.text((658, 212), buy_name[:46], fill=(20, 20, 20), font=fonts["body_b"])
    draw.text((658, 242), f"GSTIN: {record['buyer']['gstin'] or ''}", fill=(30, 30, 30), font=fonts["body"])
    draw.text((658, 272), f"Currency: {record['currency']}", fill=(70, 70, 70), font=fonts["small"])

    # Line item table
    y = 355
    cols = [50, 95, 470, 560, 640, 760, 910, 1010, width - 50]
    headers = ["#", "Description", "HSN", "Qty", "Unit Price", "Taxable Val", "GST %", "Tax Amt"]
    draw.rectangle([50, y, width - 50, y + 42], fill=accent)
    for i, h_text in enumerate(headers):
        draw.text((cols[i] + 8, y + 11), h_text, fill="white", font=fonts["body_b"])
    y += 42

    for idx, item in enumerate(record["line_items"]):
        row_bg = (255, 255, 255) if idx % 2 == 0 else tint
        draw.rectangle([50, y, width - 50, y + 42], fill=row_bg, outline=(215, 220, 228), width=1)
        vals = [
            str(idx + 1),
            _strip_non_latin_if_needed(item["description"])[:36],
            str(item["hsn_sac"] or ""),
            f"{item['quantity']:g}" if item["quantity"] is not None else "",
            _format_inr(item["unit_price"]) if item["unit_price"] is not None else "",
            _format_inr(item["taxable_value"]) if item["taxable_value"] is not None else "",
            f"{item['tax_rate_percent']:g}%" if item["tax_rate_percent"] is not None else "",
            _format_inr(item["tax_amount"]) if item["tax_amount"] is not None else "",
        ]
        for i, v in enumerate(vals):
            draw.text((cols[i] + 8, y + 12), v, fill=(25, 25, 25), font=fonts["small"])
        y += 42

    # Summary box
    y += 30
    box_x = width - 480
    draw.rectangle([box_x, y, width - 50, y + 230], fill=tint, outline=accent, width=2)
    rows = [("Subtotal (Taxable)", f"INR {_format_inr(record['subtotal'])}" if record["subtotal"] is not None else "")]
    if record.get("igst", 0) and record["igst"] > 0:
        rows.append(("IGST", f"INR {_format_inr(record['igst'])}"))
    else:
        rows.append(("CGST", f"INR {_format_inr(record['cgst'] or 0.0)}"))
        rows.append(("SGST", f"INR {_format_inr(record['sgst'] or 0.0)}"))
    sy = y + 20
    for label, val in rows:
        draw.text((box_x + 22, sy), label, fill=(40, 40, 40), font=fonts["body"])
        draw.text((box_x + 230, sy), val, fill=(20, 20, 20), font=fonts["body_b"])
        sy += 36

    draw.line([box_x + 15, sy + 6, width - 65, sy + 6], fill=accent, width=2)
    sy += 20
    total_str = f"INR {_format_inr(record['total'])}" if record["total"] is not None else ""
    draw.text((box_x + 22, sy), "GRAND TOTAL", fill=accent, font=fonts["h2"])
    draw.text((box_x + 220, sy), total_str, fill=accent, font=fonts["h2"])

    # Footer / Signature line
    draw.text((50, y + 30), "Terms: Synthetic test invoice for BharatGen Patram Innovision 2026.", fill=(90, 90, 90), font=fonts["small"])
    draw.text((50, y + 58), "No real personal, banking, or commercial records are represented.", fill=(90, 90, 90), font=fonts["small"])
    draw.line([50, y + 185, 360, y + 185], fill=(80, 80, 80), width=2)
    draw.text((50, y + 195), "Authorised Signatory", fill=(60, 60, 60), font=fonts["small"])

    # Simulate unreadable overlay for planted unreadable_field
    if record.get("error_type") == "unreadable_field":
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        od.rectangle([box_x + 205, sy - 6, width - 58, sy + 34], fill=(20, 20, 20, 235))
        od.text((box_x + 215, sy), "BLURRED", fill=(180, 180, 180, 200), font=fonts["body"])
        img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")

    # Apply realistic visual degradation
    if degradation == "rotate":
        angle = rng.choice([-4.5, -3.0, -1.8, 1.8, 3.0, 4.5])
        img = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(245, 245, 245))
    elif degradation == "blur":
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.0, 1.9)))
    elif degradation == "jpeg_low":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=rng.randint(18, 35))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    elif degradation == "low_res":
        w, h = img.size
        small = img.resize((w // 2, h // 2), Image.Resampling.BILINEAR)
        img = small.resize((w, h), Image.Resampling.BILINEAR)
    elif degradation == "stamp":
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        sx, sy_pos = rng.randint(180, 480), y + 40
        od.ellipse([sx, sy_pos, sx + 220, sy_pos + 110], outline=(180, 40, 40, 150), width=5)
        od.text((sx + 38, sy_pos + 36), rng.choice(["RECEIVED", "VERIFIED", "APPROVED"]), fill=(180, 40, 40, 150), font=fonts["stamp"])
        # Simple signature squiggle
        pts = [(90 + i * 18, y + 165 + rng.randint(-12, 12)) for i in range(12)]
        od.line(pts, fill=(25, 45, 130, 190), width=3)
        img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
    elif degradation == "cropped":
        w, h = img.size
        img = img.crop((18, 12, w - 18, h - 18)).resize((w, h), Image.Resampling.LANCZOS)

    return img


def _build_clean_invoice(
    doc_id: str,
    inv_idx: int,
    rng: random.Random,
    base_date: date,
    po_linked: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    sup_name, sup_state, sup_pan = rng.choice(SUPPLIERS)
    buy_name, buy_state, buy_pan = rng.choice(BUYERS)
    sup_gstin = _make_valid_gstin(sup_state, sup_pan)
    buy_gstin = _make_valid_gstin(buy_state, buy_pan)
    inter_state = sup_state != buy_state

    inv_date = base_date - timedelta(days=rng.randint(5, 220))
    n_items = rng.randint(1, 15)
    chosen = [rng.choice(CATALOG) for _ in range(n_items)]

    items: list[dict[str, Any]] = []
    subtotal = 0.0
    total_tax = 0.0
    for desc, hsn, base_price, rate in chosen:
        qty = rng.randint(1, 40)
        price = round(base_price * rng.uniform(0.9, 1.15), 2)
        taxable = round(qty * price, 2)
        tax_amt = round(taxable * (rate / 100.0), 2)
        subtotal += taxable
        total_tax += tax_amt
        items.append(
            {
                "description": desc,
                "hsn_sac": hsn,
                "quantity": float(qty),
                "unit_price": price,
                "taxable_value": taxable,
                "tax_rate_percent": rate,
                "tax_amount": tax_amt,
            }
        )

    subtotal = round(subtotal, 2)
    total_tax = round(total_tax, 2)
    if inter_state:
        cgst, sgst, igst = 0.0, 0.0, total_tax
    else:
        cgst = round(total_tax / 2.0, 2)
        sgst = round(total_tax - cgst, 2)
        igst = 0.0
    total = round(subtotal + cgst + sgst + igst, 2)

    po_number = f"PO-2026-{inv_idx:04d}" if po_linked else None
    po_record: dict[str, Any] | None = None
    if po_linked and po_number:
        po_record = {
            "po_number": po_number,
            "supplier_name": sup_name,
            "supplier_gstin": sup_gstin,
            "buyer_name": buy_name,
            "buyer_gstin": buy_gstin,
            "po_date": (inv_date - timedelta(days=rng.randint(3, 21))).isoformat(),
            "currency": "INR",
            "subtotal": subtotal,
            "cgst": cgst,
            "sgst": sgst,
            "igst": igst,
            "total": total,
            "line_items": [dict(x) for x in items],
        }

    inv_number = f"INV/2026/{inv_idx:04d}"
    record = {
        "document_id": doc_id,
        "invoice_number": inv_number,
        "invoice_date": inv_date.isoformat(),
        "invoice_date_display": inv_date.strftime(rng.choice(["%d/%m/%Y", "%d-%m-%Y", "%d %b %Y"])),
        "supplier": {"name": sup_name, "gstin": sup_gstin},
        "buyer": {"name": buy_name, "gstin": buy_gstin},
        "po_number": po_number,
        "line_items": items,
        "subtotal": subtotal,
        "cgst": cgst,
        "sgst": sgst,
        "igst": igst,
        "total": total,
        "currency": "INR",
        "page_numbers_used": [1],
        "error_type": "none",
        "expected_status": "AUTO_APPROVED",
        "expected_failed_rules": [],
        "is_po_mismatch": False,
        "abstained_fields": [],
    }
    return record, po_record


def _inject_error(
    record: dict[str, Any],
    po_record: dict[str, Any] | None,
    error_type: str,
    rng: random.Random,
    prior_approved: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Mutate a clean synthetic invoice (or PO) to plant a known, traceable error."""
    if error_type == "none":
        return record, po_record

    record["error_type"] = error_type
    record["expected_status"] = "NEEDS_REVIEW"

    if error_type == "line_total_error":
        it = record["line_items"][0]
        delta = round(rng.uniform(50.0, 500.0), 2)
        it["taxable_value"] = round(it["taxable_value"] + delta, 2)
        record["expected_failed_rules"] = ["R1"]
    elif error_type == "tax_error":
        it = record["line_items"][0]
        it["tax_amount"] = round(it["tax_amount"] + round(rng.uniform(25.0, 300.0), 2), 2)
        record["expected_failed_rules"] = ["R2", "R4"]
    elif error_type == "subtotal_error":
        record["subtotal"] = round(record["subtotal"] + round(rng.uniform(100.0, 1000.0), 2), 2)
        record["expected_failed_rules"] = ["R3", "R5"]
    elif error_type == "grand_total_error":
        record["total"] = round(record["total"] + round(rng.uniform(50.0, 2500.0), 2), 2)
        record["expected_failed_rules"] = ["R5"]
    elif error_type == "invalid_gst_rate":
        it = record["line_items"][0]
        it["tax_rate_percent"] = rng.choice([7.5, 15.0, 22.0, 33.0])
        it["tax_amount"] = round(it["taxable_value"] * (it["tax_rate_percent"] / 100.0), 2)
        # Reconcile totals so R6 is isolated
        total_tax = round(sum(x["tax_amount"] for x in record["line_items"]), 2)
        if record["igst"] > 0:
            record["igst"] = total_tax
        else:
            record["cgst"] = round(total_tax / 2.0, 2)
            record["sgst"] = round(total_tax - record["cgst"], 2)
        record["total"] = round(record["subtotal"] + total_tax, 2)
        record["expected_failed_rules"] = ["R6"]
    elif error_type == "future_date":
        fut = date(2027, 4, 15) + timedelta(days=rng.randint(1, 90))
        record["invoice_date"] = fut.isoformat()
        record["invoice_date_display"] = fut.strftime("%d/%m/%Y")
        record["expected_failed_rules"] = ["R7"]
    elif error_type == "invalid_gstin":
        g = record["supplier"]["gstin"]
        bad_char = "A" if g[-1] != "A" else "B"
        record["supplier"]["gstin"] = g[:-1] + bad_char
        record["expected_failed_rules"] = ["R8"]
    elif error_type == "duplicate_invoice" and prior_approved:
        dup = rng.choice(prior_approved)
        record["invoice_number"] = dup["invoice_number"]
        record["supplier"] = dict(dup["supplier"])
        record["po_number"] = None
        po_record = None
        record["expected_failed_rules"] = ["R9"]
    elif error_type == "missing_po":
        record["po_number"] = f"PO-MISSING-{rng.randint(1000, 9999)}"
        po_record = None
        record["expected_failed_rules"] = ["R10"]
    elif error_type == "po_quantity_mismatch" and po_record is not None:
        # Invoice bills more units than PO allows (keeps invoice math internally consistent!)
        it = record["line_items"][0]
        extra = rng.randint(5, 25)
        it["quantity"] = float(it["quantity"] + extra)
        it["taxable_value"] = round(it["quantity"] * it["unit_price"], 2)
        it["tax_amount"] = round(it["taxable_value"] * (it["tax_rate_percent"] / 100.0), 2)
        record["subtotal"] = round(sum(x["taxable_value"] for x in record["line_items"]), 2)
        total_tax = round(sum(x["tax_amount"] for x in record["line_items"]), 2)
        if record["igst"] > 0:
            record["igst"] = total_tax
        else:
            record["cgst"] = round(total_tax / 2.0, 2)
            record["sgst"] = round(total_tax - record["cgst"], 2)
        record["total"] = round(record["subtotal"] + total_tax, 2)
        record["is_po_mismatch"] = True
        record["expected_failed_rules"] = ["R11"]
    elif error_type == "po_price_mismatch" and po_record is not None:
        it = record["line_items"][0]
        it["unit_price"] = round(it["unit_price"] + rng.uniform(50.0, 400.0), 2)
        it["taxable_value"] = round(it["quantity"] * it["unit_price"], 2)
        it["tax_amount"] = round(it["taxable_value"] * (it["tax_rate_percent"] / 100.0), 2)
        record["subtotal"] = round(sum(x["taxable_value"] for x in record["line_items"]), 2)
        total_tax = round(sum(x["tax_amount"] for x in record["line_items"]), 2)
        if record["igst"] > 0:
            record["igst"] = total_tax
        else:
            record["cgst"] = round(total_tax / 2.0, 2)
            record["sgst"] = round(total_tax - record["cgst"], 2)
        record["total"] = round(record["subtotal"] + total_tax, 2)
        record["is_po_mismatch"] = True
        record["expected_failed_rules"] = ["R11"]
    elif error_type == "po_total_mismatch" and po_record is not None:
        po_record["total"] = round(po_record["total"] - rng.uniform(500.0, 2000.0), 2)
        record["is_po_mismatch"] = True
        record["expected_failed_rules"] = ["R11"]
    elif error_type == "po_supplier_gstin_mismatch" and po_record is not None:
        other_sup = _make_valid_gstin("24", "AABCO9876Z")
        if other_sup == po_record["supplier_gstin"]:
            other_sup = _make_valid_gstin("29", "AABCO5432Y")
        po_record["supplier_gstin"] = other_sup
        record["is_po_mismatch"] = True
        record["expected_failed_rules"] = ["R12"]
    elif error_type == "missing_required_field":
        record["invoice_number"] = None
        record["expected_failed_rules"] = ["R13"]
    elif error_type == "unreadable_field":
        record["abstained_fields"] = ["total"]
        record["expected_failed_rules"] = ["R13"]
    else:
        record["error_type"] = "none"
        record["expected_status"] = "AUTO_APPROVED"

    return record, po_record


def generate_split(
    split_name: str,
    count: int,
    seed: int,
    out_dir: Path,
    base_date: date,
    fonts: dict[str, ImageFont.ImageFont],
) -> dict[str, Any]:
    rng = random.Random(seed)
    split_dir = out_dir / split_name
    img_dir = split_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    pos: list[dict[str, Any]] = []
    prior_approved: list[dict[str, Any]] = []

    # ~42% clean AUTO_APPROVED, ~58% planted errors across all R1-R13 + ABSTAIN
    error_pool = [e for e in ERROR_TYPES if e != "none"]
    clean_count = int(round(count * 0.42))
    schedule = ["none"] * clean_count
    idx_e = 0
    while len(schedule) < count:
        schedule.append(error_pool[idx_e % len(error_pool)])
        idx_e += 1
    rng.shuffle(schedule)

    # Ensure clean examples exist before duplicates can reference them
    clean_indices = [i for i, e in enumerate(schedule) if e == "none"]
    if clean_indices:
        first_clean = clean_indices[0]
        schedule[0], schedule[first_clean] = schedule[first_clean], schedule[0]

    for i, err in enumerate(schedule, start=1):
        doc_id = f"{split_name}_{i:04d}"
        needs_po = err in {"po_quantity_mismatch", "po_price_mismatch", "po_total_mismatch", "po_supplier_gstin_mismatch"}
        po_linked = needs_po or (err == "none" and rng.random() < 0.6) or (err != "duplicate_invoice" and rng.random() < 0.45)
        record, po_rec = _build_clean_invoice(doc_id, i, rng, base_date, po_linked=po_linked)
        record, po_rec = _inject_error(record, po_rec, err, rng, prior_approved)

        # If duplicate couldn't find prior approved, fallback to line_total_error
        if err == "duplicate_invoice" and record["error_type"] == "none":
            record, po_rec = _inject_error(record, po_rec, "line_total_error", rng, prior_approved)

        template = TEMPLATES[(i - 1) % len(TEMPLATES)]
        degradation = DEGRADATIONS[0] if (i % 4 == 0 and err == "none") else rng.choice(DEGRADATIONS)
        if err == "unreadable_field":
            degradation = "blur"

        img = render_invoice_image(record, template, degradation, rng, fonts)
        img_path = img_dir / f"{doc_id}.png"
        img.save(img_path, format="PNG")

        if po_rec is not None:
            pos.append(po_rec)
        if record["error_type"] == "none":
            prior_approved.append(record)

        manifest_rows.append(
            {
                "document_id": doc_id,
                "image_path": f"{split_name}/images/{doc_id}.png",
                "template": template,
                "degradation": degradation,
                "error_type": record["error_type"],
                "expected_status": record["expected_status"],
                "expected_failed_rules": record["expected_failed_rules"],
                "is_po_mismatch": record["is_po_mismatch"],
                "abstained_fields": record["abstained_fields"],
                "po_number": record["po_number"],
                "ground_truth": {
                    "invoice_number": record["invoice_number"],
                    "invoice_date": record["invoice_date"],
                    "invoice_date_display": record["invoice_date_display"],
                    "supplier": record["supplier"],
                    "buyer": record["buyer"],
                    "po_number": record["po_number"],
                    "line_items": record["line_items"],
                    "subtotal": record["subtotal"],
                    "cgst": record["cgst"],
                    "sgst": record["sgst"],
                    "igst": record["igst"],
                    "total": record["total"],
                    "currency": record["currency"],
                    "page_numbers_used": record["page_numbers_used"],
                },
            }
        )

    manifest_path = split_dir / "manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for row in manifest_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    po_path = split_dir / "purchase_orders.json"
    with open(po_path, "w", encoding="utf-8") as f:
        json.dump(pos, f, indent=2, ensure_ascii=False)

    err_counts: dict[str, int] = {}
    deg_counts: dict[str, int] = {}
    for row in manifest_rows:
        err_counts[row["error_type"]] = err_counts.get(row["error_type"], 0) + 1
        deg_counts[row["degradation"]] = deg_counts.get(row["degradation"], 0) + 1

    return {
        "split": split_name,
        "count": len(manifest_rows),
        "po_count": len(pos),
        "error_distribution": dict(sorted(err_counts.items())),
        "degradation_distribution": dict(sorted(deg_counts.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Indian GST invoice dataset.")
    parser.add_argument("--seed", type=int, default=20261228, help="Fixed random seed.")
    parser.add_argument("--dev-count", type=int, default=100, help="Number of dev documents.")
    parser.add_argument("--test-count", type=int, default=120, help="Number of held-out test documents.")
    parser.add_argument("--out-dir", type=str, default="synth/generated", help="Output directory.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_date = date(2026, 12, 20)
    fonts = _load_fonts()

    dev_summary = generate_split("dev", args.dev_count, args.seed, out_dir, base_date, fonts)
    test_summary = generate_split("test", args.test_count, args.seed + 1000, out_dir, base_date, fonts)

    summary = {
        "seed": args.seed,
        "dev_seed": args.seed,
        "test_seed": args.seed + 1000,
        "total_documents": dev_summary["count"] + test_summary["count"],
        "synthetic_only": True,
        "splits": {"dev": dev_summary, "test": test_summary},
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
