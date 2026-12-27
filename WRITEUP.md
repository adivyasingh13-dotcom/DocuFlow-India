# DocuFlow India — Zero Silent Errors

**Track 3 Submission Write-Up | BharatGen Patram Innovision 2026**  
**Model:** `bharatgenai/Patram1.5-7B` (Apache-2.0) | **Repository License:** Apache-2.0

---

## 1. Problem & Impact

Indian businesses process vast volumes of GST invoices and purchase orders every day. Manual entry causes arithmetic errors, GST slab mistakes, duplicate billing, invalid GSTINs, and supplier or quantity discrepancies against purchase orders. Replacing humans with a standalone Vision-Language Model (VLM) introduces a worse risk: **silent errors** — fluent, confident-looking JSON extractions that contain wrong quantities, totals, or tax amounts and get automatically approved without raising an alarm. In financial operations, a silent error costs far more than admitting uncertainty.

## 2. Solution & Central Innovation

DocuFlow India enforces **Zero Silent Errors** through a strict architectural separation: **AI perceives; deterministic code verifies; humans resolve ambiguity.**

1. **Perception (`Patram 1.5 7B`):** Reads scanned/degraded invoice images into strict JSON (`prompts/extract_invoice_v1.txt`) with explicit `"ABSTAIN"` signals for unreadable or obscured fields.
2. **Safe Parsing:** Validates JSON strictly; allows **one** repair retry (`prompts/repair_json_v1.txt`), then fails safe to `EXTRACTION_FAILED`.
3. **Deterministic Normalisation:** Converts Indian number formats (`1,23,456.00 → 123456.00`), dates (`DD/MM/YYYY` variants), currencies, and GSTINs while preserving raw extracted values for audit.
4. **Verification Engine (`R1–R13`, ₹0.01 tolerance):** Pure Python checks verify line totals (`R1`), line taxes (`R2`), subtotal (`R3`), CGST+SGST/IGST reconciliation (`R4`), grand total (`R5`), configured GST slabs (`R6`), date validity (`R7`), mod-36 GSTIN check digits (`R8`), duplicate approved invoices (`R9`), PO existence (`R10`), full line-level PO matching (`R11`), PO supplier GSTIN matching (`R12`), and required-field presence (`R13`).
5. **Approval Gate:** Documents receive `AUTO_APPROVED` **only** when zero rules fail, zero fields are marked `ABSTAIN`, and zero parse warnings occur. Everything else routes to `NEEDS_REVIEW` with plain-English explanations.

**Core Differentiator — PO-to-Invoice Matching:** When an invoice bills `120 Office Chairs` at `₹2,000` (`₹2,40,000` taxable) against a PO authorizing `100 Office Chairs` (`₹2,00,000` taxable), internal invoice math passes (`R1–R5` PASS), yet `R11` deterministically flags: *`Quantity differs for 'Office Chairs'. Expected: 100, Actual: 120, Difference: +20 units.`* → `NEEDS_REVIEW`.

## 3. Genuine Patram 1.5 Integration

DocuFlow abstracts model execution behind `DocumentReader` (`docuflow/models/patram_client.py`):
- **`TransformersReader`:** Loads `bharatgenai/Patram1.5-7B` (`google/siglip2-so400m-patch14-384` + `allenai/Olmo-3-7B-Instruct`, `trust_remote_code=True`) in BF16/FP16 or optional 4-bit/8-bit `bitsandbytes` quantization.
- **`VLLMReader`:** Queries a self-hosted `vllm serve bharatgenai/Patram1.5-7B --trust-remote-code` OpenAI-compatible vision endpoint.
- **`MockReader`:** Unit tests **only**; `eval/run_eval.py` strictly exits with error code `2` if `--reader mock` is passed.

BharatGen's hosted managed API is waitlist-only (unverified); DocuFlow does not invent speculative hosted API endpoints.

## 4. Architecture & Product

- **Backend:** FastAPI + SQLAlchemy + SQLite (`POST /documents`, `GET /documents/{id}`, `POST /documents/{id}/review`, `GET /batches/{id}/export.csv`, `GET /batches/{id}/export.json`, `POST /pos`, `GET /pos`, `GET /audit-logs`, `GET /evaluation/latest`).
- **Frontend:** 10-page Streamlit enterprise dashboard covering Dashboard, Upload, Processing Results, Validation Centre, Purchase Orders, PO Matching, Human Review (side-by-side document preview + edits + attribution), Document History/Exports, Analytics, and About.
- **Security & Privacy:** Magic-byte content validation (PDF/PNG/JPEG, ≤10 MB, ≤5 pages), random UUID filenames, path-traversal guards, no committed secrets, and privacy-safe audit logs storing document IDs and rule outcomes only.

## 5. Reproducible Evaluation & Honest Status

- **Dataset (`synth/generate_dataset.py`, seed `20261228`):** **220 fully synthetic Indian GST invoices** (`100 dev` / `120 held-out test`, 146 linked POs), 3 templates, 1–15 line items, CGST+SGST & IGST, 7 degradations (±5° rotation, blur, JPEG compression, low-res, stamps, cropping), and 15 planted error classes. Zero PII.
- **Automated Tests:** `pytest -v tests/` → **25 passed, 0 failed**.
- **Validation Engine Stress Test (`results/validation_stress_test.md`, 120 held-out test docs, NO MODEL):** On ground-truth synthetic JSON with planted faults, the deterministic engine achieved **0 / 120 silent errors** (vs. **70 / 120** blind auto-approve baseline), **70 / 70 (100%) catch rate**, **100% PO mismatch recall** (`TP=17, FN=0`), and **58.62% PO mismatch precision** (`FP=12`, attributable to non-PO planted faults like `grand_total_error`/`invalid_gstin` legitimately disagreeing with unmodified POs).
- **Official End-to-End Patram 1.5 Benchmark (`results/results.json`):** **Pending GPU execution.** Our local development machine is CPU-only (8.27 GB RAM, no CUDA GPU), whereas native BF16 `Patram1.5-7B` requires ~18–24 GB VRAM. Running `bash eval/run_patram_gpu.sh transformers test` on a single A10G/L4/RTX 3090/4090/A100 populates all Metrics A–H (`results.json`, `results.md`, `failures.md`) automatically.

## 6. Limitations & Next Steps

1. **No fabricated scores:** End-to-end Patram 1.5 field accuracy, abstention precision/recall, and GPU latency remain unreported until executed on CUDA hardware.
2. **Real-world domain gap:** Expanding beyond digital synthetic invoices to handwritten challans, thermal receipts, trade discounts, TDS/cess, reverse-charge invoices, and GRN three-way matching.
3. **Full Indic fonts:** Bundling Noto Sans Devanagari/Tamil fonts in the synthetic generator to stress-test mixed-script extraction end-to-end on Patram 1.5.
