"""Validation-engine fault-injection stress test (CPU-only verification of R1–R13).

IMPORTANT TRANSPARENCY NOTICE:
This script does NOT run BharatGen Patram 1.5 7B and is NOT a vision-language extraction
benchmark. It feeds ground-truth synthetic JSON (with planted errors and ABSTAIN tokens)
directly into DocuFlow's normalisation + R1–R13 validation + PO matching engine to verify
that the deterministic safety layer achieves its designed invariants.

Outputs are strictly isolated to `results/validation_stress_test.json` and `.md` so they
can never be confused with official `make eval` Patram 1.5 benchmark results.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path
from typing import Any

from docuflow.config import get_settings, load_gst_config
from docuflow.normalise.normaliser import normalise_invoice
from docuflow.schemas import ABSTAIN_TOKEN, ApprovalStatus
from docuflow.validation.rules import validate_invoice
from eval.metrics import (
    compute_evaluation_metrics,
    get_git_commit_hash,
    render_results_markdown,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify deterministic validation engine R1–R13 (NO LLM).")
    parser.add_argument("--split", type=str, default="test", choices=["dev", "test"])
    parser.add_argument("--dataset-dir", type=str, default="synth/generated")
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    settings = get_settings()
    gst_cfg = load_gst_config()
    split_dir = Path(args.dataset_dir) / args.split
    manifest_rows = [
        json.loads(line)
        for line in (split_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    po_list = json.loads((split_dir / "purchase_orders.json").read_text(encoding="utf-8"))
    po_map = {p["po_number"].strip().upper(): p for p in po_list if p.get("po_number")}

    approved_seen: dict[tuple[str, str], str] = {}
    records: list[dict[str, Any]] = []
    ref_date = date(2026, 12, 27)

    for row in manifest_rows:
        gt = json.loads(json.dumps(row["ground_truth"]))  # deep copy
        # Simulate exact Patram ABSTAIN on unreadable planted cases
        for field in row.get("abstained_fields", []):
            if field in gt:
                gt[field] = ABSTAIN_TOKEN

        t0 = time.perf_counter()
        norm = normalise_invoice(gt)
        results, po_match, status = validate_invoice(
            norm,
            po_lookup=lambda num: po_map.get(num.strip().upper()),
            duplicate_lookup=lambda g, inv_no: approved_seen.get((g.upper(), inv_no.strip())),
            gst_config=gst_cfg,
            reference_date=ref_date,
            current_document_id=row["document_id"],
        )
        latency = round(time.perf_counter() - t0, 6)

        if status == ApprovalStatus.AUTO_APPROVED and norm.supplier_gstin and norm.invoice_number:
            approved_seen[(norm.supplier_gstin.upper(), norm.invoice_number.strip())] = row["document_id"]

        records.append(
            {
                "document_id": row["document_id"],
                "error_type": row["error_type"],
                "is_po_mismatch": row["is_po_mismatch"],
                "abstained_fields": row["abstained_fields"],
                "ground_truth": row["ground_truth"],
                "normalised": norm,
                "po_match": po_match,
                "status": status.value,
                "baseline_status": ApprovalStatus.AUTO_APPROVED.value,
                "failed_rules": [r.rule_id for r in results if r.outcome.value == "FAIL"],
                "latency_seconds": latency,
                "page_count": 1,
            }
        )

    metrics = compute_evaluation_metrics(
        records,
        reader_name="ORACLE_GROUND_TRUTH_NO_MODEL",
        model_name="NONE (Deterministic Engine Fault-Injection Test Only)",
        prompt_version=settings.prompt_path.stem,
        git_commit=get_git_commit_hash(),
        split=args.split,
        benchmark_type="VALIDATION_ENGINE_STRESS_TEST_ONLY",
        tolerance=float(gst_cfg.get("tolerance_inr", 0.01)),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "validation_stress_test.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = (
        "> **DISCLAIMER:** This report tests the **deterministic R1–R13 validation and PO-matching engine** "
        "on ground-truth synthetic JSON with planted faults. It does **NOT** evaluate `bharatgenai/Patram1.5-7B` "
        "visual extraction accuracy. Run `make eval` on a GPU host for real end-to-end Patram 1.5 benchmarks.\n\n"
        + render_results_markdown(metrics, "DocuFlow India — Validation Engine Stress Test (No Model)")
    )
    (out_dir / "validation_stress_test.md").write_text(md, encoding="utf-8")
    print(
        f"Validation stress test complete ({len(records)} docs): "
        f"Silent errors = {metrics['metric_a_silent_error_rate']['numerator']}/{metrics['total_documents']}, "
        f"Catch rate = {metrics['metric_b_catch_rate']['numerator']}/{metrics['metric_b_catch_rate']['denominator']}, "
        f"PO recall = {metrics['metric_e_po_matching']['recall']}"
    )


if __name__ == "__main__":
    main()
