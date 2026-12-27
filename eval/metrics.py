"""Evaluation metric calculations (Metrics A–H) for DocuFlow India.

All comparisons use exact matching after normalisation and ₹0.01 tolerance for money.
"""

from __future__ import annotations

import subprocess
from typing import Any

from docuflow.normalise.normaliser import normalise_date, normalise_gstin, normalise_number, normalise_text
from docuflow.schemas import ABSTAIN_TOKEN, ApprovalStatus, InvoiceNormalised, POMatchReport


def get_git_commit_hash() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "uncommitted"


def get_gpu_info() -> dict[str, Any]:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                "cuda_available": True,
                "device_name": torch.cuda.get_device_name(0),
                "total_vram_gb": round(props.total_memory / (1024**3), 2),
                "torch_version": torch.__version__,
            }
        return {
            "cuda_available": False,
            "device_name": "CPU_ONLY",
            "total_vram_gb": 0.0,
            "torch_version": torch.__version__,
        }
    except Exception as exc:
        return {"cuda_available": False, "device_name": f"UNKNOWN ({exc})", "total_vram_gb": 0.0}


def _eq_str(pred: str | None, gt: str | None) -> bool:
    if pred is None and gt is None:
        return True
    if pred is None or gt is None:
        return False
    return pred.strip().lower() == gt.strip().lower()


def _eq_num(pred: float | None, gt: float | None, tol: float = 0.01) -> bool:
    if pred is None and gt is None:
        return True
    if pred is None or gt is None:
        return False
    return abs(float(pred) - float(gt)) <= tol + 1e-9


def is_extraction_exact_match(pred: InvoiceNormalised, gt: dict[str, Any], tol: float = 0.01) -> bool:
    """Check whether normalised extraction matches ground-truth key fields."""
    gt_inv_no, _, _ = normalise_text(gt.get("invoice_number"))
    gt_date, _, _ = normalise_date(gt.get("invoice_date"))
    gt_sup = gt.get("supplier") or {}
    gt_sup_name, _, _ = normalise_text(gt_sup.get("name"))
    gt_sup_gstin, _, _ = normalise_gstin(gt_sup.get("gstin"))
    gt_po, _, _ = normalise_text(gt.get("po_number"))
    gt_total, _, _ = normalise_number(gt.get("total"))

    if not _eq_str(pred.invoice_number, gt_inv_no):
        return False
    if not _eq_str(pred.invoice_date, gt_date):
        return False
    if not _eq_str(pred.supplier_name, gt_sup_name):
        return False
    if not _eq_str(pred.supplier_gstin, gt_sup_gstin):
        return False
    if not _eq_str(pred.po_number, gt_po):
        return False
    if not _eq_num(pred.total, gt_total, tol):
        return False

    gt_items = gt.get("line_items") or []
    if len(pred.line_items) != len(gt_items):
        return False
    for p_it, g_it in zip(pred.line_items, gt_items):
        if not _eq_str(p_it.description, g_it.get("description")):
            return False
        if not _eq_num(p_it.quantity, g_it.get("quantity"), tol):
            return False
        if not _eq_num(p_it.unit_price, g_it.get("unit_price"), tol):
            return False
        if not _eq_num(p_it.taxable_value, g_it.get("taxable_value"), tol):
            return False
        if not _eq_num(p_it.tax_amount, g_it.get("tax_amount"), tol):
            return False
    return True


def _safe_ratio(num: int, den: int) -> float | None:
    if den == 0:
        return None
    return round(num / den, 4)


def compute_evaluation_metrics(
    records: list[dict[str, Any]],
    *,
    reader_name: str,
    model_name: str,
    prompt_version: str,
    git_commit: str,
    split: str,
    benchmark_type: str = "PATRAM_END_TO_END",
    tolerance: float = 0.01,
) -> dict[str, Any]:
    """Compute Metrics A–H from per-document evaluation records."""
    n = len(records)

    # Metric A: Silent Error Rate (incorrect document output that ended in AUTO_APPROVED)
    doc_silent_errors = 0
    doc_auto_approved = 0
    baseline_silent_errors = 0
    baseline_auto_approved = 0

    # Metric B: Catch Rate (planted errors ending in NEEDS_REVIEW)
    planted_error_total = 0
    planted_error_caught = 0

    # Metric C: Field Accuracy
    field_hits: dict[str, int] = {
        "invoice_number": 0,
        "invoice_date": 0,
        "supplier_name": 0,
        "supplier_gstin": 0,
        "po_number": 0,
        "item_descriptions": 0,
        "quantities": 0,
        "unit_prices": 0,
        "taxable_values": 0,
        "tax_amounts": 0,
        "total": 0,
    }
    field_totals: dict[str, int] = {k: 0 for k in field_hits}

    # Metric D: Abstention precision & recall (at field level)
    abs_tp = abs_fp = abs_fn = 0

    # Metric E: PO Matching precision & recall
    po_tp = po_fp = po_fn = 0

    # Metric F: Review Load
    needs_review_count = 0
    extraction_failed_count = 0

    # Metric G: Performance
    total_latency = 0.0
    total_pages = 0

    failures: list[dict[str, Any]] = []

    for rec in records:
        gt = rec["ground_truth"]
        err_type = rec["error_type"]
        has_planted_error = err_type != "none"
        status = rec["status"]
        baseline_status = rec["baseline_status"]
        pred: InvoiceNormalised | None = rec.get("normalised")
        po_report: POMatchReport | None = rec.get("po_match")

        total_latency += float(rec.get("latency_seconds", 0.0))
        total_pages += int(rec.get("page_count", 1))

        if status == ApprovalStatus.AUTO_APPROVED.value:
            doc_auto_approved += 1
        elif status == ApprovalStatus.NEEDS_REVIEW.value:
            needs_review_count += 1
        elif status == ApprovalStatus.EXTRACTION_FAILED.value:
            extraction_failed_count += 1

        if baseline_status == ApprovalStatus.AUTO_APPROVED.value:
            baseline_auto_approved += 1

        # A document is "incorrect" if it has a planted error OR extraction mismatches GT
        extraction_ok = False
        if pred is not None:
            extraction_ok = is_extraction_exact_match(pred, gt, tol=tolerance)
        is_doc_incorrect = has_planted_error or (not extraction_ok)

        if is_doc_incorrect and status == ApprovalStatus.AUTO_APPROVED.value:
            doc_silent_errors += 1
            failures.append(
                {
                    "document_id": rec["document_id"],
                    "category": "SILENT_ERROR",
                    "error_type": err_type,
                    "status": status,
                    "detail": "Incorrect document was AUTO_APPROVED by DocuFlow.",
                }
            )
        if is_doc_incorrect and baseline_status == ApprovalStatus.AUTO_APPROVED.value:
            baseline_silent_errors += 1

        if has_planted_error:
            planted_error_total += 1
            if status == ApprovalStatus.NEEDS_REVIEW.value:
                planted_error_caught += 1
            else:
                failures.append(
                    {
                        "document_id": rec["document_id"],
                        "category": "MISSED_PLANTED_ERROR",
                        "error_type": err_type,
                        "status": status,
                        "detail": f"Planted error '{err_type}' ended in status '{status}' instead of NEEDS_REVIEW.",
                    }
                )
        elif status != ApprovalStatus.AUTO_APPROVED.value:
            failures.append(
                {
                    "document_id": rec["document_id"],
                    "category": "FALSE_REVIEW_FLAG",
                    "error_type": err_type,
                    "status": status,
                    "failed_rules": rec.get("failed_rules", []),
                    "detail": f"Clean document routed to '{status}'.",
                }
            )

        # PO matching metrics
        gt_po_mismatch = bool(rec.get("is_po_mismatch", False))
        pred_po_mismatch = bool(po_report and po_report.po_found and not po_report.matched)
        if gt_po_mismatch and pred_po_mismatch:
            po_tp += 1
        elif (not gt_po_mismatch) and pred_po_mismatch:
            po_fp += 1
        elif gt_po_mismatch and (not pred_po_mismatch):
            po_fn += 1

        # Abstention metrics
        gt_abstained = set(rec.get("abstained_fields") or [])
        pred_abstained = set(pred.abstained_fields) if pred else set()
        abs_tp += len(gt_abstained & pred_abstained)
        abs_fp += len(pred_abstained - gt_abstained)
        abs_fn += len(gt_abstained - pred_abstained)

        # Field accuracy
        gt_sup = gt.get("supplier") or {}
        scalar_checks = [
            ("invoice_number", pred.invoice_number if pred else None, normalise_text(gt.get("invoice_number"))[0], False),
            ("invoice_date", pred.invoice_date if pred else None, normalise_date(gt.get("invoice_date"))[0], False),
            ("supplier_name", pred.supplier_name if pred else None, normalise_text(gt_sup.get("name"))[0], False),
            ("supplier_gstin", pred.supplier_gstin if pred else None, normalise_gstin(gt_sup.get("gstin"))[0], False),
            ("po_number", pred.po_number if pred else None, normalise_text(gt.get("po_number"))[0], False),
            ("total", pred.total if pred else None, normalise_number(gt.get("total"))[0], True),
        ]
        for fname, pval, gval, is_num in scalar_checks:
            if fname in gt_abstained:
                # For abstained fields, skip exact string check in field accuracy
                continue
            field_totals[fname] += 1
            ok = _eq_num(pval, gval, tolerance) if is_num else _eq_str(pval, gval)
            if ok:
                field_hits[fname] += 1

        gt_items = gt.get("line_items") or []
        pred_items = pred.line_items if pred else []
        for idx, g_it in enumerate(gt_items):
            p_it = pred_items[idx] if idx < len(pred_items) else None
            for fname, pval, gval, is_num in (
                ("item_descriptions", p_it.description if p_it else None, g_it.get("description"), False),
                ("quantities", p_it.quantity if p_it else None, g_it.get("quantity"), True),
                ("unit_prices", p_it.unit_price if p_it else None, g_it.get("unit_price"), True),
                ("taxable_values", p_it.taxable_value if p_it else None, g_it.get("taxable_value"), True),
                ("tax_amounts", p_it.tax_amount if p_it else None, g_it.get("tax_amount"), True),
            ):
                field_totals[fname] += 1
                if p_it is not None and (_eq_num(pval, gval, tolerance) if is_num else _eq_str(pval, gval)):
                    field_hits[fname] += 1

    field_accuracy = {
        k: {
            "correct": field_hits[k],
            "total": field_totals[k],
            "accuracy": _safe_ratio(field_hits[k], field_totals[k]),
        }
        for k in field_hits
    }

    abs_prec = _safe_ratio(abs_tp, abs_tp + abs_fp)
    abs_rec = _safe_ratio(abs_tp, abs_tp + abs_fn)
    po_prec = _safe_ratio(po_tp, po_tp + po_fp)
    po_rec = _safe_ratio(po_tp, po_tp + po_fn)

    return {
        "benchmark_type": benchmark_type,
        "reader_name": reader_name,
        "model_name": model_name,
        "prompt_version": prompt_version,
        "git_commit": git_commit,
        "split": split,
        "total_documents": n,
        "gpu_info": get_gpu_info(),
        "metric_a_silent_error_rate": {
            "numerator": doc_silent_errors,
            "denominator": n,
            "rate": _safe_ratio(doc_silent_errors, n),
            "among_auto_approved_numerator": doc_silent_errors,
            "among_auto_approved_denominator": doc_auto_approved,
            "rate_among_auto_approved": _safe_ratio(doc_silent_errors, doc_auto_approved),
        },
        "metric_b_catch_rate": {
            "numerator": planted_error_caught,
            "denominator": planted_error_total,
            "rate": _safe_ratio(planted_error_caught, planted_error_total),
        },
        "metric_c_field_accuracy": field_accuracy,
        "metric_d_abstention": {
            "tp": abs_tp,
            "fp": abs_fp,
            "fn": abs_fn,
            "precision": abs_prec,
            "recall": abs_rec,
        },
        "metric_e_po_matching": {
            "tp": po_tp,
            "fp": po_fp,
            "fn": po_fn,
            "precision": po_prec,
            "recall": po_rec,
        },
        "metric_f_review_load": {
            "needs_review": needs_review_count,
            "auto_approved": doc_auto_approved,
            "extraction_failed": extraction_failed_count,
            "denominator": n,
            "rate": _safe_ratio(needs_review_count, n),
        },
        "metric_g_performance": {
            "total_seconds": round(total_latency, 4),
            "total_pages": total_pages,
            "seconds_per_page": round(total_latency / total_pages, 4) if total_pages else None,
        },
        "metric_h_baseline_comparison": {
            "baseline_auto_approved": baseline_auto_approved,
            "baseline_silent_errors": baseline_silent_errors,
            "baseline_silent_error_rate": _safe_ratio(baseline_silent_errors, n),
            "docuflow_auto_approved": doc_auto_approved,
            "docuflow_silent_errors": doc_silent_errors,
            "docuflow_silent_error_rate": _safe_ratio(doc_silent_errors, n),
            "silent_errors_prevented": baseline_silent_errors - doc_silent_errors,
        },
        "failures": failures,
    }


def _pct(val: float | None) -> str:
    return "N/A" if val is None else f"{val * 100:.2f}%"


def render_results_markdown(metrics: dict[str, Any], title: str) -> str:
    m_a = metrics["metric_a_silent_error_rate"]
    m_b = metrics["metric_b_catch_rate"]
    m_d = metrics["metric_d_abstention"]
    m_e = metrics["metric_e_po_matching"]
    m_f = metrics["metric_f_review_load"]
    m_g = metrics["metric_g_performance"]
    m_h = metrics["metric_h_baseline_comparison"]
    gpu = metrics["gpu_info"]

    lines = [
        f"# {title}",
        "",
        f"- **Benchmark Type:** `{metrics['benchmark_type']}`",
        f"- **Reader:** `{metrics['reader_name']}`",
        f"- **Model:** `{metrics['model_name']}`",
        f"- **Prompt Version:** `{metrics['prompt_version']}`",
        f"- **Git Commit:** `{metrics['git_commit']}`",
        f"- **Split:** `{metrics['split']}` ({metrics['total_documents']} documents)",
        f"- **Hardware:** `{gpu.get('device_name')}` (CUDA: `{gpu.get('cuda_available')}`, VRAM: `{gpu.get('total_vram_gb')} GB`)",
        "",
        "## Summary Metrics (A–H)",
        "",
        "| Metric | Value | Detail |",
        "| :--- | :--- | :--- |",
        f"| **A. Silent Error Rate (DocuFlow)** | **{_pct(m_a['rate'])}** | {m_a['numerator']} / {m_a['denominator']} docs (among auto-approved: {m_a['among_auto_approved_numerator']} / {m_a['among_auto_approved_denominator']}) |",
        f"| **B. Planted Error Catch Rate** | **{_pct(m_b['rate'])}** | {m_b['numerator']} / {m_b['denominator']} planted errors routed to `NEEDS_REVIEW` |",
        f"| **D. Abstention Precision / Recall** | {_pct(m_d['precision'])} / {_pct(m_d['recall'])} | TP={m_d['tp']}, FP={m_d['fp']}, FN={m_d['fn']} |",
        f"| **E. PO Matching Precision / Recall** | {_pct(m_e['precision'])} / {_pct(m_e['recall'])} | TP={m_e['tp']}, FP={m_e['fp']}, FN={m_e['fn']} |",
        f"| **F. Human Review Load** | {_pct(m_f['rate'])} | {m_f['needs_review']} review / {m_f['auto_approved']} auto-approved / {m_f['extraction_failed']} failed |",
        f"| **G. Performance** | {m_g['seconds_per_page']} s/page | {m_g['total_seconds']}s across {m_g['total_pages']} pages |",
        f"| **H. Baseline Silent Error Rate** | {_pct(m_h['baseline_silent_error_rate'])} | {m_h['baseline_silent_errors']} / {metrics['total_documents']} ({m_h['silent_errors_prevented']} silent errors prevented) |",
        "",
        "## Metric C — Per-Field Accuracy",
        "",
        "| Field | Correct | Total | Accuracy |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for fname, stats in metrics["metric_c_field_accuracy"].items():
        lines.append(f"| `{fname}` | {stats['correct']} | {stats['total']} | {_pct(stats['accuracy'])} |")

    lines.append("")
    return "\n".join(lines)


def render_failures_markdown(metrics: dict[str, Any], title: str) -> str:
    failures = metrics.get("failures", [])
    lines = [
        f"# {title}",
        "",
        f"Total flagged entries: **{len(failures)}** (out of {metrics['total_documents']} documents).",
        "",
    ]
    if not failures:
        lines.append("Zero failures recorded.")
        return "\n".join(lines) + "\n"

    lines.append("| Document ID | Category | Error Type | Status | Detail |")
    lines.append("| :--- | :--- | :--- | :--- | :--- |")
    for f in failures:
        detail = str(f.get("detail", "")).replace("|", "/")
        lines.append(
            f"| `{f['document_id']}` | `{f['category']}` | `{f['error_type']}` | `{f['status']}` | {detail} |"
        )
    lines.append("")
    return "\n".join(lines)
