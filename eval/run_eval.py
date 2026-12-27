"""Official reproducible evaluation script (`make eval`).

STRICT SAFETY RULES:
1. REFUSES to run with MockReader under any circumstances.
2. Prints reader name, model name, prompt version, and git commit hash.
3. Generates results/results.json, results/results.md, and results/failures.md ONLY
   from actual bharatgenai/Patram1.5-7B inference runs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

from PIL import Image

from docuflow.config import get_settings, load_gst_config, load_prompt_text
from docuflow.models.patram_client import ReaderUnavailableError, build_reader
from docuflow.normalise.normaliser import normalise_invoice
from docuflow.pipeline.json_parser import parse_with_single_repair
from docuflow.schemas import ApprovalStatus
from docuflow.validation.rules import validate_invoice
from eval.metrics import (
    compute_evaluation_metrics,
    get_git_commit_hash,
    render_failures_markdown,
    render_results_markdown,
)


def _load_manifest(split_dir: Path) -> list[dict[str, Any]]:
    manifest_path = split_dir / "manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found at {manifest_path}. Generate dataset first with `make synth`."
        )
    rows: list[dict[str, Any]] = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_pos(split_dir: Path) -> dict[str, dict[str, Any]]:
    po_path = split_dir / "purchase_orders.json"
    if not po_path.exists():
        return {}
    data = json.loads(po_path.read_text(encoding="utf-8"))
    return {p["po_number"].strip().upper(): p for p in data if p.get("po_number")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run official DocuFlow India evaluation using Patram 1.5.")
    parser.add_argument("--reader", type=str, default="transformers", help="transformers | vllm (mock FORBIDDEN)")
    parser.add_argument("--split", type=str, default="test", choices=["dev", "test"], help="Dataset split.")
    parser.add_argument("--dataset-dir", type=str, default="synth/generated", help="Synthetic dataset root.")
    parser.add_argument("--out-dir", type=str, default="results", help="Output directory for results.")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for smoke testing (0 = full split).")
    args = parser.parse_args()

    if args.reader.strip().lower() == "mock":
        print("ERROR: MockReader is strictly forbidden in `make eval`.", file=sys.stderr)
        sys.exit(2)

    settings = get_settings()
    gst_cfg = load_gst_config()
    prompt_path = settings.prompt_path
    repair_prompt_path = settings.repair_prompt_path
    prompt_version = prompt_path.stem
    git_commit = get_git_commit_hash()

    reader = build_reader(reader_type=args.reader, settings=settings, allow_mock=False)
    r_low = reader.reader_name.lower()
    if reader.is_mock or "mock" in r_low or "oracle" in r_low:
        print(
            f"ERROR: Refusing to execute official evaluation with reader '{reader.reader_name}'.",
            file=sys.stderr,
        )
        sys.exit(2)

    ref_date = date(2026, 12, 27)
    print("=== DocuFlow India Official Evaluation ===")
    print(f"Reader Name    : {reader.reader_name}")
    print(f"Model Name     : {reader.model_name}")
    print(f"Prompt Version : {prompt_version}")
    print(f"Git Commit     : {git_commit}")
    print(f"Reference Date : {ref_date.isoformat()}")
    print(f"Split          : {args.split}")
    print("==========================================")

    dataset_dir = Path(args.dataset_dir)
    split_dir = dataset_dir / args.split
    rows = _load_manifest(split_dir)
    if args.limit and args.limit > 0:
        rows = rows[: args.limit]
    po_map = _load_pos(split_dir)

    extract_prompt = load_prompt_text(prompt_path)
    repair_prompt = load_prompt_text(repair_prompt_path)

    # Track approved invoices in-memory during eval to mirror R9 duplicate detection
    approved_seen: dict[tuple[str, str], str] = {}
    eval_records: list[dict[str, Any]] = []

    for idx, row in enumerate(rows, start=1):
        img_path = dataset_dir / row["image_path"]
        with Image.open(img_path) as im:
            img = im.convert("RGB")

        t0 = time.perf_counter()
        try:
            resp = reader.read_pages([img], extract_prompt)
        except ReaderUnavailableError as exc:
            print(f"\nFATAL: Patram reader unavailable: {exc}", file=sys.stderr)
            print(
                "No results were written. Run on a CUDA GPU host (24 GB+ VRAM for BF16, "
                "or 4-bit quantization / vLLM) — see docs/MODEL_LIMITS.md.",
                file=sys.stderr,
            )
            sys.exit(3)

        parsed = parse_with_single_repair(reader, resp.text, repair_prompt)
        latency = round(time.perf_counter() - t0, 4)

        if not parsed.success or parsed.parsed is None:
            eval_records.append(
                {
                    "document_id": row["document_id"],
                    "error_type": row["error_type"],
                    "is_po_mismatch": row["is_po_mismatch"],
                    "abstained_fields": row["abstained_fields"],
                    "ground_truth": row["ground_truth"],
                    "normalised": None,
                    "po_match": None,
                    "status": ApprovalStatus.EXTRACTION_FAILED.value,
                    "baseline_status": ApprovalStatus.EXTRACTION_FAILED.value,
                    "failed_rules": [],
                    "latency_seconds": latency,
                    "page_count": 1,
                }
            )
        else:
            norm = normalise_invoice(parsed.parsed)
            results, po_match, status = validate_invoice(
                norm,
                po_lookup=lambda num: po_map.get(num.strip().upper()),
                duplicate_lookup=lambda g, inv_no: approved_seen.get((g.upper(), inv_no.strip())),
                gst_config=gst_cfg,
                reference_date=ref_date,
                current_document_id=row["document_id"],
            )
            if status == ApprovalStatus.AUTO_APPROVED and norm.supplier_gstin and norm.invoice_number:
                approved_seen[(norm.supplier_gstin.upper(), norm.invoice_number.strip())] = row["document_id"]

            eval_records.append(
                {
                    "document_id": row["document_id"],
                    "error_type": row["error_type"],
                    "is_po_mismatch": row["is_po_mismatch"],
                    "abstained_fields": row["abstained_fields"],
                    "ground_truth": row["ground_truth"],
                    "normalised": norm,
                    "po_match": po_match,
                    "status": status.value,
                    # Metric H Baseline: same Patram outputs, validation disabled, auto-approve all parsed
                    "baseline_status": ApprovalStatus.AUTO_APPROVED.value,
                    "failed_rules": [r.rule_id for r in results if r.outcome.value == "FAIL"],
                    "latency_seconds": latency,
                    "page_count": 1,
                }
            )

        if idx % 10 == 0 or idx == len(rows):
            print(f"Processed {idx}/{len(rows)} documents...")

    metrics = compute_evaluation_metrics(
        eval_records,
        reader_name=reader.reader_name,
        model_name=reader.model_name,
        prompt_version=prompt_version,
        git_commit=git_commit,
        split=args.split,
        benchmark_type="PATRAM_END_TO_END",
        tolerance=float(gst_cfg.get("tolerance_inr", 0.01)),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "results.md").write_text(
        render_results_markdown(metrics, "DocuFlow India — Official Patram 1.5 Evaluation Results"),
        encoding="utf-8",
    )
    (out_dir / "failures.md").write_text(
        render_failures_markdown(metrics, "DocuFlow India — Patram 1.5 Evaluation Failures"),
        encoding="utf-8",
    )
    print(f"\nSaved official evaluation results to {out_dir}/results.json, results.md, failures.md")


if __name__ == "__main__":
    main()
