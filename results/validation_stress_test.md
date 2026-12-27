> **DISCLAIMER:** This report tests the **deterministic R1–R13 validation and PO-matching engine** on ground-truth synthetic JSON with planted faults. It does **NOT** evaluate `bharatgenai/Patram1.5-7B` visual extraction accuracy. Run `make eval` on a GPU host for real end-to-end Patram 1.5 benchmarks.

# DocuFlow India — Validation Engine Stress Test (No Model)

- **Benchmark Type:** `VALIDATION_ENGINE_STRESS_TEST_ONLY`
- **Reader:** `ORACLE_GROUND_TRUTH_NO_MODEL`
- **Model:** `NONE (Deterministic Engine Fault-Injection Test Only)`
- **Prompt Version:** `extract_invoice_v1`
- **Git Commit:** `uncommitted`
- **Split:** `test` (120 documents)
- **Hardware:** `CPU_ONLY` (CUDA: `False`, VRAM: `0.0 GB`)

## Summary Metrics (A–H)

| Metric | Value | Detail |
| :--- | :--- | :--- |
| **A. Silent Error Rate (DocuFlow)** | **0.00%** | 0 / 120 docs (among auto-approved: 0 / 50) |
| **B. Planted Error Catch Rate** | **100.00%** | 70 / 70 planted errors routed to `NEEDS_REVIEW` |
| **D. Abstention Precision / Recall** | 100.00% / 100.00% | TP=4, FP=0, FN=0 |
| **E. PO Matching Precision / Recall** | 58.62% / 100.00% | TP=17, FP=12, FN=0 |
| **F. Human Review Load** | 58.33% | 70 review / 50 auto-approved / 0 failed |
| **G. Performance** | 0.0018 s/page | 0.2196s across 120 pages |
| **H. Baseline Silent Error Rate** | 58.33% | 70 / 120 (70 silent errors prevented) |

## Metric C — Per-Field Accuracy

| Field | Correct | Total | Accuracy |
| :--- | ---: | ---: | ---: |
| `invoice_number` | 120 | 120 | 100.00% |
| `invoice_date` | 120 | 120 | 100.00% |
| `supplier_name` | 120 | 120 | 100.00% |
| `supplier_gstin` | 120 | 120 | 100.00% |
| `po_number` | 120 | 120 | 100.00% |
| `item_descriptions` | 922 | 922 | 100.00% |
| `quantities` | 922 | 922 | 100.00% |
| `unit_prices` | 922 | 922 | 100.00% |
| `taxable_values` | 922 | 922 | 100.00% |
| `tax_amounts` | 922 | 922 | 100.00% |
| `total` | 116 | 116 | 100.00% |
