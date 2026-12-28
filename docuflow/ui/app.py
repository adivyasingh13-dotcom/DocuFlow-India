"""DocuFlow India — Professional 10-Page Streamlit Application.

Pages:
1. Dashboard
2. Upload Documents
3. Processing Results
4. Validation Centre
5. Purchase Orders
6. PO Matching
7. Human Review
8. Document History
9. Analytics
10. About DocuFlow
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is importable when executed as `streamlit run docuflow/ui/app.py`
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pandas as pd
import streamlit as st
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import joinedload

# Bridge Streamlit Cloud secrets into environment variables before loading settings
try:
    for _key in ("DOCUFLOW_READER", "VLLM_BASE_URL", "VLLM_API_KEY", "PATRAM_MODEL_ID", "HF_TOKEN"):
        if _key in st.secrets and _key not in os.environ:
            os.environ[_key] = str(st.secrets[_key])
except Exception:
    pass

from docuflow.config import get_settings
from docuflow.models.patram_client import ReaderUnavailableError, build_reader
from docuflow.pipeline.ingestion import IngestionError
from docuflow.pipeline.processor import process_uploaded_document
from docuflow.schemas import ApprovalStatus, POCreateRequest, POLineItemSchema
from docuflow.storage.database import (
    AuditLogRecord,
    DocumentRecord,
    ReviewDecisionRecord,
    get_session_factory,
    init_db,
)
from docuflow.storage.repository import (
    create_purchase_order,
    document_record_to_dict,
    export_batch_csv,
    get_po_by_number,
    list_purchase_orders,
    log_audit_event,
)
from docuflow.storage.demo_loader import (
    DEMO_READER_NAME,
    load_demo_verification_batch,
)
from docuflow.storage.seed_demo import seed_demo_pos

settings = get_settings()
init_db()


def _has_local_torch() -> bool:
    return importlib.util.find_spec("torch") is not None


def _is_live_reader_ready() -> bool:
    return settings.reader_type == "vllm" or (settings.reader_type == "transformers" and _has_local_torch())

st.set_page_config(
    page_title="DocuFlow India — Zero Silent Errors",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean enterprise CSS
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .metric-card {
        background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;
        padding: 14px 16px; margin-bottom: 10px;
    }
    .metric-label { font-size: 0.78rem; color: #475569; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
    .metric-val { font-size: 1.65rem; font-weight: 700; color: #0f172a; margin-top: 4px; }
    .badge {
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        font-size: 0.75rem; font-weight: 700; letter-spacing: 0.03em;
    }
    .badge-ok { background: #dcfce7; color: #166534; }
    .badge-warn { background: #fef3c7; color: #92400e; }
    .badge-err { background: #fee2e2; color: #991b1b; }
    .badge-info { background: #dbeafe; color: #1e40af; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _get_db():
    return get_session_factory()()


def _status_badge(status: str) -> str:
    if status in {ApprovalStatus.AUTO_APPROVED.value, ApprovalStatus.REVIEWED_APPROVED.value, "PASS"}:
        cls = "badge-ok"
    elif status in {ApprovalStatus.NEEDS_REVIEW.value, "SKIPPED"}:
        cls = "badge-warn"
    elif status in {ApprovalStatus.EXTRACTION_FAILED.value, ApprovalStatus.REVIEWED_REJECTED.value, "FAIL"}:
        cls = "badge-err"
    else:
        cls = "badge-info"
    return f'<span class="badge {cls}">{status}</span>'


def _load_all_docs() -> list[dict[str, Any]]:
    db = _get_db()
    try:
        stmt = (
            select(DocumentRecord)
            .options(joinedload(DocumentRecord.reviews))
            .order_by(DocumentRecord.created_at.desc())
        )
        rows = db.execute(stmt).unique().scalars().all()
        return [document_record_to_dict(r, include_reviews=True) for r in rows]
    finally:
        db.close()


def _load_eval_json(filename: str) -> dict[str, Any] | None:
    path = settings.results_dir / filename
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if filename == "results.json":
                rname = str(data.get("reader_name", "")).lower()
                if data.get("benchmark_type") != "PATRAM_END_TO_END" or "mock" in rname or "oracle" in rname:
                    return None
            return data
        except Exception:
            return None
    return None


def _kpi_card(label: str, value: str) -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-val">{value}</div></div>',
        unsafe_allow_html=True,
    )


def _show_doc_preview(doc_id: str) -> None:
    db = _get_db()
    try:
        rec = db.execute(select(DocumentRecord).where(DocumentRecord.id == doc_id)).scalar_one_or_none()
        if rec is None:
            st.info("Document record not found.")
            return
        if rec.reader_name == DEMO_READER_NAME or not rec.stored_filename:
            st.info(
                "**Interactive Demo Record (NO AI Model):** Loaded from `synth/generated/dev/` "
                "ground-truth JSON and verified live through the real normaliser, **R1–R13** engine, "
                "and PO matcher. No raster image is stored on disk for this record."
            )
            return
        file_path = (settings.upload_dir / rec.stored_filename).resolve()
        if not file_path.exists():
            st.info("Stored document file is not present on disk.")
            return
        if rec.mime_type in {"image/png", "image/jpeg"}:
            st.image(Image.open(file_path), caption=rec.original_filename, use_container_width=True)
        else:
            from docuflow.pipeline.renderer import render_document_pages

            pages = render_document_pages(file_path, rec.mime_type)
            for idx, page in enumerate(pages, start=1):
                st.image(page, caption=f"{rec.original_filename} — Page {idx}/{len(pages)}", use_container_width=True)
    finally:
        db.close()


# Sidebar Navigation
with st.sidebar:
    st.title("DocuFlow India")
    st.caption("Zero Silent Errors | Track 3")
    st.divider()
    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Upload Documents",
            "Processing Results",
            "Validation Centre",
            "Purchase Orders",
            "PO Matching",
            "Human Review",
            "Document History",
            "Analytics",
            "About DocuFlow",
        ],
    )
    st.divider()
    st.caption(f"Reader: `{settings.reader_type}`")
    st.caption(f"Model: `{settings.patram_model_id}`")
    if settings.reader_type == "vllm":
        st.success("AI Backend: vLLM Connected", icon="🟢")
    elif _has_local_torch():
        st.success("AI Backend: Local Torch Ready", icon="🟢")
    else:
        st.warning("AI Backend: Fail-Safe (No GPU)", icon="⚠️")

    if st.button("Load Interactive Demo (10 Docs)", type="primary", use_container_width=True):
        d_added, p_added = load_demo_verification_batch()
        st.success(f"Loaded {d_added} demo invoice(s) & {p_added} PO(s).")
        st.rerun()
    st.caption("Demo feeds synthetic JSON through real R1–R13 & PO matching (**no AI model**).")

    if st.button("Seed Sample POs", use_container_width=True):
        added = seed_demo_pos()
        st.success(f"Added {added} synthetic PO(s).")


# ---------------------------------------------------------------------------
# 1. DASHBOARD
# ---------------------------------------------------------------------------
if page == "Dashboard":
    st.header("Executive Dashboard")
    st.caption("Real-time overview of document verification, PO discrepancies, and evaluation status.")

    docs = _load_all_docs()
    total_docs = len(docs)
    auto_app = sum(1 for d in docs if d["status"] == ApprovalStatus.AUTO_APPROVED.value)
    needs_rev = sum(1 for d in docs if d["status"] == ApprovalStatus.NEEDS_REVIEW.value)
    ext_fail = sum(1 for d in docs if d["status"] == ApprovalStatus.EXTRACTION_FAILED.value)
    mismatch_count = sum(
        len((d.get("po_match") or {}).get("mismatches", []))
        for d in docs
        if d.get("po_match")
    )

    official_eval = _load_eval_json("results.json")
    silent_str = (
        f"{official_eval['metric_a_silent_error_rate']['numerator']} / {official_eval['metric_a_silent_error_rate']['denominator']}"
        if official_eval
        else "Pending GPU"
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        _kpi_card("Total Processed", str(total_docs))
    with c2:
        _kpi_card("Auto-Approved", str(auto_app))
    with c3:
        _kpi_card("Needs Review", str(needs_rev))
    with c4:
        _kpi_card("Extraction Failed", str(ext_fail))
    with c5:
        _kpi_card("PO Mismatches", str(mismatch_count))
    with c6:
        _kpi_card("Eval Silent Errors", silent_str)

    if not official_eval:
        st.info(
            "Official end-to-end `bharatgenai/Patram1.5-7B` benchmark results (`results/results.json`) "
            "have not yet been generated on a CUDA GPU host. See the **Analytics** page for the "
            "deterministic validation-engine stress test and GPU reproduction instructions."
        )

    if any(d.get("reader_name") == DEMO_READER_NAME for d in docs):
        st.warning(
            "**Transparency Notice:** One or more records below came from `GROUND_TRUTH_DEMO_NO_MODEL` "
            "(synthetic ground-truth JSON from `synth/generated/dev/` run through the real R1–R13 "
            "validation and PO-matching engine). They do **not** represent Patram 1.5 visual extraction."
        )

    st.subheader("Recent Activity")
    if docs:
        df = pd.DataFrame(
            [
                {
                    "Document ID": d["document_id"][:10],
                    "Filename": d["original_filename"],
                    "Invoice #": d["invoice_number"] or "—",
                    "Supplier": d["supplier_name"] or "—",
                    "PO #": d["po_number"] or "—",
                    "Total (INR)": f"₹{d['total']:,.2f}" if d["total"] is not None else "—",
                    "Status": d["status"],
                    "Latency (s)": round(d["latency_seconds"], 3),
                }
                for d in docs[:15]
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info(
            "No documents processed yet! Click below to load **10 curated synthetic Indian GST invoices** "
            "(clean approvals + planted R1/R2/R4/R5/R8/R10/R11/R12/R13 & PO mismatches) through the "
            "**real deterministic verification engine** — zero GPU required."
        )
        if st.button("Load Interactive Demo (10 Invoices — Validation Engine Only)", type="primary"):
            d_added, p_added = load_demo_verification_batch()
            st.success(f"Loaded {d_added} demo invoice(s) and {p_added} PO(s).")
            st.rerun()


# ---------------------------------------------------------------------------
# 2. UPLOAD DOCUMENTS
# ---------------------------------------------------------------------------
elif page == "Upload Documents":
    st.header("Upload Documents")
    st.caption("Accepts PDF (max 5 pages), PNG, or JPG up to 10 MB. File type is verified by content magic bytes.")

    batch_id = st.text_input("Batch ID (optional)", value="demo_batch")
    uploaded = st.file_uploader(
        "Drop invoice files here",
        type=["pdf", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )

    if uploaded and st.button("Process Uploaded Documents", type="primary"):
        try:
            reader = build_reader(settings=settings, allow_mock=False)
        except Exception as exc:
            st.error(f"Could not initialise reader backend: {exc}")
            st.stop()

        for uf in uploaded:
            with st.spinner(f"Processing {uf.name} with {reader.reader_name} ({reader.model_name})..."):
                db = _get_db()
                try:
                    res = process_uploaded_document(
                        db=db,
                        data=uf.getvalue(),
                        original_filename=uf.name,
                        reader=reader,
                        batch_id=batch_id or None,
                    )
                    if res.status == ApprovalStatus.AUTO_APPROVED:
                        st.success(f"{uf.name} → AUTO_APPROVED (ID: `{res.document_id[:10]}`)")
                    elif res.status == ApprovalStatus.NEEDS_REVIEW:
                        st.warning(f"{uf.name} → NEEDS_REVIEW (ID: `{res.document_id[:10]}`)")
                    else:
                        st.error(
                            f"{uf.name} → {res.status.value}: {res.error_message or 'See Processing Results.'}"
                        )
                        if not _is_live_reader_ready():
                            st.info(
                                "**Fail-Safe Verified (Zero Silent Errors):** Your file passed magic-byte "
                                "security validation and was safely logged as `EXTRACTION_FAILED` because no "
                                "`bharatgenai/Patram1.5-7B` GPU backend is connected to this CPU-only Streamlit host. "
                                "See **Processing Results** to preview the uploaded document, or click "
                                "**Load Interactive Demo (10 Docs)** in the sidebar to test the full R1–R13 & PO matching flow."
                            )
                except IngestionError as exc:
                    st.error(f"{uf.name} rejected: {exc}")
                except (ReaderUnavailableError, ModuleNotFoundError) as exc:
                    st.error(
                        f"{uf.name} → EXTRACTION_FAILED: Patram 1.5 backend unavailable in this "
                        f"environment (no GPU / PyTorch runtime). Zero silent approval performed. ({exc})"
                    )
                    if not _is_live_reader_ready():
                        st.info(
                            "**Fail-Safe Verified (Zero Silent Errors):** Connect a live GPU backend "
                            "via `DOCUFLOW_READER=\"vllm\"` and `VLLM_BASE_URL` in Streamlit Secrets, "
                            "or click **Load Interactive Demo (10 Docs)** in the sidebar."
                        )
                finally:
                    db.close()

    st.divider()
    if not _is_live_reader_ready():
        st.warning(
            "**No GPU backend connected on this host.** Uploading your own PDF/image safely verifies "
            "the file and logs `EXTRACTION_FAILED` (never silently approving). To enable **live Patram 1.5 "
            "extraction**, run `notebooks/patram15_colab.ipynb` on a GPU host and set `DOCUFLOW_READER=\"vllm\"` "
            "and `VLLM_BASE_URL` in Streamlit Secrets."
        )
    st.caption(
        "Note: Live document reading requires `bharatgenai/Patram1.5-7B` running via `TransformersReader` "
        "(CUDA GPU, ~18–24 GB VRAM for BF16 or 4-bit quantized) or `VLLMReader` (`VLLM_BASE_URL`). "
        "MockReader is intentionally blocked outside automated unit tests."
    )


# ---------------------------------------------------------------------------
# 3. PROCESSING RESULTS
# ---------------------------------------------------------------------------
elif page == "Processing Results":
    st.header("Processing Results")
    docs = _load_all_docs()
    if not docs:
        st.info("No processed documents available yet.")
    else:
        options = {f"{d['original_filename']} | {d['status']} | {d['document_id'][:8]}": d for d in docs}
        sel_label = st.selectbox("Select document", list(options.keys()))
        doc = options[sel_label]

        st.markdown(f"**Status:** {_status_badge(doc['status'])}", unsafe_allow_html=True)
        left, right = st.columns([1, 1.2])
        with left:
            st.subheader("Original Document")
            _show_doc_preview(doc["document_id"])

        with right:
            norm = doc.get("normalised_extraction") or {}
            st.subheader("Extracted & Normalised Fields")
            summary_rows = {
                "Invoice Number": norm.get("invoice_number"),
                "Invoice Date": norm.get("invoice_date"),
                "Supplier Name": norm.get("supplier_name"),
                "Supplier GSTIN": norm.get("supplier_gstin"),
                "Buyer Name": norm.get("buyer_name"),
                "Buyer GSTIN": norm.get("buyer_gstin"),
                "PO Number": norm.get("po_number"),
                "Subtotal": f"₹{norm['subtotal']:,.2f}" if norm.get("subtotal") is not None else None,
                "CGST / SGST / IGST": f"₹{norm.get('cgst') or 0:,.2f} / ₹{norm.get('sgst') or 0:,.2f} / ₹{norm.get('igst') or 0:,.2f}",
                "Grand Total": f"₹{norm['total']:,.2f}" if norm.get("total") is not None else None,
            }
            st.table(pd.DataFrame([{"Field": k, "Value": v if v is not None else "—"} for k, v in summary_rows.items()]))

            items = norm.get("line_items") or []
            if items:
                st.subheader("Line Items")
                st.dataframe(pd.DataFrame(items), use_container_width=True, hide_index=True)

            if doc.get("error_message"):
                st.error(f"Error: {doc['error_message']}")

        tabs = st.tabs(["Validation Outcomes", "PO Comparison", "Raw JSON"])
        with tabs[0]:
            rules = doc.get("validation_results") or []
            if rules:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {"Rule": r["rule_id"], "Name": r["name"], "Outcome": r["outcome"], "Explanation": r["explanation"]}
                            for r in rules
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No validation results recorded.")
        with tabs[1]:
            pm = doc.get("po_match")
            if not pm:
                st.info("Invoice is not linked to a purchase order.")
            else:
                st.write(f"**Summary:** {pm.get('summary')}")
                if pm.get("mismatches"):
                    st.dataframe(pd.DataFrame(pm["mismatches"]), use_container_width=True, hide_index=True)
                else:
                    st.success("All checked PO fields match.")
        with tabs[2]:
            st.json(doc.get("raw_extraction") or {})


# ---------------------------------------------------------------------------
# 4. VALIDATION CENTRE
# ---------------------------------------------------------------------------
elif page == "Validation Centre":
    st.header("Validation Centre (Rules R1–R13)")
    docs = _load_all_docs()
    if not docs:
        st.info("No processed documents available yet.")
    else:
        options = {f"{d['original_filename']} | {d['invoice_number'] or '—'} ({d['document_id'][:8]})": d for d in docs}
        doc = options[st.selectbox("Inspect validation rules for", list(options.keys()))]
        rules = doc.get("validation_results") or []
        if not rules:
            st.warning("No rule evaluations stored for this document (likely extraction failed).")
        else:
            for r in rules:
                with st.container(border=True):
                    c1, c2 = st.columns([0.18, 0.82])
                    with c1:
                        st.markdown(f"**{r['rule_id']}** {_status_badge(r['outcome'])}", unsafe_allow_html=True)
                    with c2:
                        st.markdown(f"**{r['name']}** — {r['explanation']}")


# ---------------------------------------------------------------------------
# 5. PURCHASE ORDERS
# ---------------------------------------------------------------------------
elif page == "Purchase Orders":
    st.header("Purchase Orders")
    q = st.text_input("Search by PO number, supplier name, or GSTIN")
    db = _get_db()
    try:
        pos = list_purchase_orders(db, query=q)
    finally:
        db.close()

    if pos:
        df_pos = pd.DataFrame(
            [
                {
                    "PO Number": p["po_number"],
                    "Supplier": p["supplier_name"],
                    "Supplier GSTIN": p["supplier_gstin"] or "—",
                    "Date": p["po_date"] or "—",
                    "Line Items": len(p["line_items"]),
                    "Total (INR)": f"₹{p['total']:,.2f}" if p["total"] is not None else "—",
                }
                for p in pos
            ]
        )
        st.dataframe(df_pos, use_container_width=True, hide_index=True)

        sel_po = st.selectbox("View PO Details", [p["po_number"] for p in pos])
        po_detail = next(p for p in pos if p["po_number"] == sel_po)
        st.subheader(f"Line Items — {po_detail['po_number']}")
        st.dataframe(pd.DataFrame(po_detail["line_items"]), use_container_width=True, hide_index=True)
    else:
        st.info("No purchase orders stored. Click **Seed Sample POs** in the sidebar or create one below.")

    with st.expander("Create New Purchase Order"):
        with st.form("create_po_form"):
            po_num = st.text_input("PO Number", value="PO-2026-NEW")
            sup_name = st.text_input("Supplier Name", value="Demo Supplies Pvt Ltd")
            sup_gstin = st.text_input("Supplier GSTIN", value="")
            item_desc = st.text_input("Item Description", value="Office Chairs")
            c1, c2, c3 = st.columns(3)
            qty = c1.number_input("Quantity", min_value=1.0, value=100.0)
            unit_price = c2.number_input("Unit Price (INR)", min_value=0.0, value=2000.0)
            tax_rate = c3.selectbox("GST Rate %", [0.0, 5.0, 12.0, 18.0, 28.0], index=3)
            submitted = st.form_submit_button("Save Purchase Order")
            if submitted:
                db = _get_db()
                try:
                    req = POCreateRequest(
                        po_number=po_num,
                        supplier_name=sup_name,
                        supplier_gstin=sup_gstin or None,
                        line_items=[
                            POLineItemSchema(
                                description=item_desc,
                                quantity=qty,
                                unit_price=unit_price,
                                tax_rate_percent=tax_rate,
                            )
                        ],
                    )
                    create_purchase_order(db, req)
                    st.success(f"Created PO '{po_num}'.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
                finally:
                    db.close()


# ---------------------------------------------------------------------------
# 6. PO MATCHING
# ---------------------------------------------------------------------------
elif page == "PO Matching":
    st.header("PO-to-Invoice Matching")
    st.caption("Deterministic comparison of supplier GSTIN, PO number, descriptions, quantities, unit prices, taxes, and grand totals.")
    docs = [d for d in _load_all_docs() if d.get("po_match")]
    if not docs:
        st.info("No PO-linked invoices have been processed yet.")
    else:
        for d in docs:
            pm = d["po_match"]
            with st.expander(f"{d['original_filename']} ↔ {pm.get('po_number')} — {'MATCHED' if pm.get('matched') else 'MISMATCH'}"):
                st.write(pm.get("summary"))
                if pm.get("mismatches"):
                    st.dataframe(pd.DataFrame(pm["mismatches"]), use_container_width=True, hide_index=True)
                else:
                    st.success("Zero discrepancies detected.")


# ---------------------------------------------------------------------------
# 7. HUMAN REVIEW
# ---------------------------------------------------------------------------
elif page == "Human Review":
    st.header("Human Review Queue")
    queue = [d for d in _load_all_docs() if d["status"] in {ApprovalStatus.NEEDS_REVIEW.value, ApprovalStatus.EXTRACTION_FAILED.value}]
    if not queue:
        st.success("Review queue is clear — no documents awaiting manual verification.")
    else:
        options = {f"{d['original_filename']} | {d['status']} | {d['document_id'][:8]}": d for d in queue}
        doc = options[st.selectbox("Select document to review", list(options.keys()))]
        norm = doc.get("normalised_extraction") or {}

        c_img, c_form = st.columns([1, 1.2])
        with c_img:
            _show_doc_preview(doc["document_id"])
        with c_form:
            st.subheader("Discrepancy Explanations")
            for r in (doc.get("validation_results") or []):
                if r["outcome"] == "FAIL":
                    st.error(f"**{r['rule_id']} ({r['name']}):** {r['explanation']}")

            with st.form("review_form"):
                reviewer_id = st.text_input("Reviewer ID / Email", value="reviewer@docuflow.local")
                inv_no = st.text_input("Invoice Number", value=str(norm.get("invoice_number") or ""))
                inv_date = st.text_input("Invoice Date (YYYY-MM-DD)", value=str(norm.get("invoice_date") or ""))
                sup_name = st.text_input("Supplier Name", value=str(norm.get("supplier_name") or ""))
                sup_gstin = st.text_input("Supplier GSTIN", value=str(norm.get("supplier_gstin") or ""))
                total_val = st.text_input("Grand Total (INR)", value=str(norm.get("total") or ""))
                decision = st.selectbox("Decision", ["APPROVE", "REJECT", "NEEDS_REVIEW"])
                notes = st.text_area("Review Notes")
                if st.form_submit_button("Submit Review Decision", type="primary"):
                    db = _get_db()
                    try:
                        rec = db.execute(select(DocumentRecord).where(DocumentRecord.id == doc["document_id"])).scalar_one()
                        corrected = {
                            "invoice_number": inv_no or None,
                            "invoice_date": inv_date or None,
                            "supplier_name": sup_name or None,
                            "supplier_gstin": sup_gstin or None,
                        }
                        if total_val:
                            try:
                                corrected["total"] = float(total_val.replace(",", ""))
                            except ValueError:
                                pass
                        db.add(
                            ReviewDecisionRecord(
                                document_id=rec.id,
                                reviewer_id=reviewer_id,
                                decision=decision,
                                notes=notes,
                                corrected_fields_json=json.dumps(corrected, ensure_ascii=False),
                            )
                        )
                        rec.status = (
                            ApprovalStatus.REVIEWED_APPROVED.value
                            if decision == "APPROVE"
                            else ApprovalStatus.REVIEWED_REJECTED.value
                            if decision == "REJECT"
                            else ApprovalStatus.NEEDS_REVIEW.value
                        )
                        norm.update(corrected)
                        rec.normalised_extraction_json = json.dumps(norm, ensure_ascii=False)
                        rec.invoice_number = corrected["invoice_number"]
                        rec.invoice_date = corrected["invoice_date"]
                        rec.supplier_name = corrected["supplier_name"]
                        rec.supplier_gstin = corrected["supplier_gstin"]
                        if "total" in corrected:
                            rec.total = corrected["total"]
                        db.commit()
                        log_audit_event(db, "HUMAN_REVIEW", document_id=rec.id, actor=reviewer_id, status=rec.status)
                        st.success(f"Recorded {decision} for document {rec.id[:10]}.")
                        st.rerun()
                    finally:
                        db.close()


# ---------------------------------------------------------------------------
# 8. DOCUMENT HISTORY
# ---------------------------------------------------------------------------
elif page == "Document History":
    st.header("Document History & Exports")
    docs = _load_all_docs()
    if not docs:
        st.info("No documents recorded yet.")
    else:
        db = _get_db()
        try:
            csv_data = export_batch_csv(db, batch_id="all")
        finally:
            db.close()

        c1, c2 = st.columns(2)
        c1.download_button("Export All as CSV", csv_data, file_name="docuflow_history.csv", mime="text/csv")
        c2.download_button(
            "Export All as JSON",
            json.dumps(docs, indent=2, ensure_ascii=False),
            file_name="docuflow_history.json",
            mime="application/json",
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Document ID": d["document_id"],
                        "Batch": d["batch_id"] or "—",
                        "Filename": d["original_filename"],
                        "Status": d["status"],
                        "Invoice #": d["invoice_number"] or "—",
                        "Supplier": d["supplier_name"] or "—",
                        "PO #": d["po_number"] or "—",
                        "Total": d["total"],
                        "Reader": d["reader_name"],
                        "Created": d["created_at"],
                    }
                    for d in docs
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )


# ---------------------------------------------------------------------------
# 9. ANALYTICS
# ---------------------------------------------------------------------------
elif page == "Analytics":
    st.header("Evaluation Analytics")
    st.caption("Displays ONLY real measured outputs from saved JSON evaluation artifacts — never fabricated scores.")

    official = _load_eval_json("results.json")
    stress = _load_eval_json("validation_stress_test.json")

    st.subheader("1. Official End-to-End Patram 1.5 Benchmark (`results/results.json`)")
    if official:
        ma = official["metric_a_silent_error_rate"]
        mb = official["metric_b_catch_rate"]
        me = official["metric_e_po_matching"]
        mf = official["metric_f_review_load"]
        mh = official["metric_h_baseline_comparison"]
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            _kpi_card("Silent Error Rate", f"{ma['rate']*100:.2f}%" if ma["rate"] is not None else "N/A")
        with c2:
            _kpi_card("Catch Rate", f"{mb['rate']*100:.2f}%" if mb["rate"] is not None else "N/A")
        with c3:
            _kpi_card("PO Recall", f"{me['recall']*100:.2f}%" if me["recall"] is not None else "N/A")
        with c4:
            _kpi_card("Review Load", f"{mf['rate']*100:.2f}%" if mf["rate"] is not None else "N/A")

        st.bar_chart(
            pd.DataFrame(
                {
                    "Silent Errors": [mh["baseline_silent_errors"], mh["docuflow_silent_errors"]],
                },
                index=["Baseline (No Validation)", "DocuFlow (R1–R13 + PO)"],
            )
        )
        fa = official["metric_c_field_accuracy"]
        st.dataframe(
            pd.DataFrame(
                [{"Field": k, "Correct": v["correct"], "Total": v["total"], "Accuracy %": round((v["accuracy"] or 0) * 100, 2)} for k, v in fa.items()]
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.warning(
            "No official `results/results.json` found yet. This workspace is CPU-only (8 GB RAM, no CUDA GPU), "
            "so native `bharatgenai/Patram1.5-7B` BF16 inference (~18–24 GB VRAM) cannot run here. "
            "Execute `bash eval/run_patram_gpu.sh transformers test` on a 24 GB+ GPU host to populate real metrics."
        )

    st.divider()
    st.subheader("2. Validation Engine Stress Test (`results/validation_stress_test.json`)")
    if stress:
        st.info(
            "**Transparency Notice:** This section verifies the **deterministic R1–R13 validation and PO-matching "
            "engine** on synthetic ground-truth JSON with planted errors. It does **NOT** represent Patram 1.5 visual "
            "extraction accuracy."
        )
        ma = stress["metric_a_silent_error_rate"]
        mb = stress["metric_b_catch_rate"]
        me = stress["metric_e_po_matching"]
        mh = stress["metric_h_baseline_comparison"]
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            _kpi_card("Engine Silent Errors", f"{ma['numerator']} / {ma['denominator']}")
        with c2:
            _kpi_card("Planted Error Catch", f"{mb['numerator']} / {mb['denominator']}")
        with c3:
            _kpi_card("PO Match Precision/Recall", f"{(me['precision'] or 0)*100:.1f}% / {(me['recall'] or 0)*100:.1f}%")
        with c4:
            _kpi_card("Baseline Silent Errors", f"{mh['baseline_silent_errors']} / {stress['total_documents']}")
        st.bar_chart(
            pd.DataFrame(
                {"Silent Errors (120 Held-Out Test Docs)": [mh["baseline_silent_errors"], mh["docuflow_silent_errors"]]},
                index=["Blind Auto-Approve Baseline", "DocuFlow Engine (R1–R13 + PO)"],
            )
        )
        perf = stress.get("metric_g_performance") or {}
        if perf.get("seconds_per_page") is not None:
            st.caption(
                f"Deterministic CPU engine throughput: **{perf['seconds_per_page']:.4f} s/page** "
                f"({perf.get('total_seconds', 0):.4f}s total for {perf.get('total_pages', 120)} docs)."
            )
    else:
        st.info("Run `make eval-oracle` to generate the deterministic validation-engine stress test report.")


# ---------------------------------------------------------------------------
# 10. ABOUT DOCUFLOW
# ---------------------------------------------------------------------------
elif page == "About DocuFlow":
    st.header("About DocuFlow India")
    st.markdown(
        """
        **Project Title:** AI-Powered Indian Invoice Verification, Purchase Order Matching and Silent-Error Prevention System  
        **Hackathon:** BharatGen Patram Innovision 2026 | **Track 3 — Zero Silent Errors**  
        **Core Model:** `bharatgenai/Patram1.5-7B` (Apache-2.0 open weights, Hugging Face)

        ### Architecture Principle: Never Trust AI Blindly
        1. **Document Reading (`Patram 1.5`):** Reads scanned/degraded Indian GST invoices into strict JSON with `ABSTAIN` signals for unreadable fields.
        2. **Deterministic Normalisation:** Handles Indian number formats (`1,23,456.00 → 123456.00`), dates, currencies, and GSTIN whitespace while preserving raw values for audit.
        3. **Validation Engine (`R1–R13`):** Pure Python verification with `₹0.01` tolerance covering arithmetic, GST slabs, mod-36 GSTIN checksums, duplicate invoices, required fields, and PO-to-Invoice matching.
        4. **Approval Gate:** Documents are `AUTO_APPROVED` **only** when zero rules fail, zero fields are abstained, and zero parse warnings occurred. Everything else routes to human review.
        5. **Privacy & Safety:** Content-based upload validation, random filenames, no secrets in code, privacy-preserving audit logs (IDs & rule outcomes only), and 100% synthetic demo data.
        """
    )
