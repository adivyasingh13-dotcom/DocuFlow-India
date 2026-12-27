# DocuFlow India — Zero Silent Errors

**AI-Powered Indian Invoice Verification, Purchase Order Matching & Silent-Error Prevention System**  
*BharatGen Patram Innovision 2026 | Track 3: Zero Silent Errors*

DocuFlow India pairs **BharatGen Patram 1.5 7B** (`bharatgenai/Patram1.5-7B`, Apache-2.0) with a **deterministic Python verification engine (Rules R1–R13)** and a **Purchase Order matching database** so AI extraction errors are caught and routed to human reviewers instead of being silently approved.

---

## Key Features

- **Genuine Patram 1.5 Integration:** Common `DocumentReader` interface with:
  - `TransformersReader` (native Hugging Face open-weights loader, `trust_remote_code=True`, BF16/FP16 + optional 4-bit/8-bit `bitsandbytes` quantization).
  - `VLLMReader` (OpenAI-compatible vision client for self-hosted `vllm serve bharatgenai/Patram1.5-7B --trust-remote-code`).
  - `MockReader` (unit tests **only** — strictly refused by `make eval`).
- **Strict JSON Extraction & Abstention:** Uses `prompts/extract_invoice_v1.txt` with explicit `"ABSTAIN"` instructions and a single repair pass (`prompts/repair_json_v1.txt`) before failing safe to `EXTRACTION_FAILED`.
- **Indian Financial Normalisation:** Converts `1,23,456.00`, `₹ 2,00,000/-`, `DD/MM/YYYY` variants, tax rates, currencies, and GSTIN spacing while preserving raw extracted values for audit.
- **Deterministic Validation Engine (`R1–R13`, ₹0.01 tolerance):** Line math, tax math, subtotal/tax/grand-total reconciliation, configurable GST slabs (`config/gst.yaml`), date bounds, mod-36 GSTIN check digit, duplicate invoice blocking, PO existence, line-level PO matching, supplier GSTIN matching, and required-field presence.
- **PO-to-Invoice Matching:** Compares supplier GSTIN, PO number, item descriptions, quantities, unit prices, taxable values, tax calculations, and grand total — generating exact plain-English mismatch explanations.
- **Full-Stack Product:** FastAPI REST backend (`docuflow/api/main.py`) + 10-page Streamlit enterprise dashboard (`docuflow/ui/app.py`) + SQLite storage + CSV/JSON exports + privacy-safe audit logs.
- **Reproducible Synthetic Dataset:** 220 synthetic Indian GST invoices (`100 dev / 120 held-out test`, seed `20261228`), 3 visual templates, 7 realistic scan degradations, and planted errors covering all 13 rules. Zero real personal or financial data.

---

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full Mermaid pipeline diagram and layer responsibilities.

```text
docuflow-india/
  docuflow/
    api/main.py              # FastAPI backend
    models/patram_client.py  # TransformersReader, VLLMReader, MockReader
    normalise/normaliser.py  # Indian number/date/GSTIN normalisation
    pipeline/                # Ingestion, pypdfium2 renderer, JSON repair, orchestrator
    storage/                 # SQLAlchemy ORM, repository, demo PO seeder
    validation/rules.py      # Deterministic rules R1–R13 & PO matching
    ui/app.py                # 10-page Streamlit frontend
  prompts/                   # extract_invoice_v1.txt, repair_json_v1.txt
  config/gst.yaml            # GST slabs, state codes 01–37, tolerance, limits
  synth/generate_dataset.py  # Reproducible 220-doc synthetic invoice generator
  eval/                      # run_eval.py (GPU), run_validation_stress.py (CPU), metrics.py
  tests/                     # 25 pytest unit & integration tests
  docs/                      # ARCHITECTURE, MODEL_LIMITS, OPEN_QUESTIONS, DEMO_SCRIPT, GPU_EXECUTION
  results/                   # Evaluation outputs (official + validation stress test)
```

---

## Quick Start

### 1. Install Dependencies
```bash
git clone <your-repo-url>
cd docuflow-india
cp .env.example .env
make install
```
For Linux CUDA GPU hosts running Patram 1.5 locally or via vLLM:
```bash
make install-gpu
```

### 2. Generate Synthetic Dataset & Seed Sample POs
```bash
make synth
make seed
```

### 3. Run Automated Tests
```bash
make test
```

### 4. Run Backend API & Streamlit UI
```bash
make api   # FastAPI on http://127.0.0.1:8000 (docs at /docs)
make ui    # Streamlit on http://localhost:8501
```

### 5. Run Evaluation

**Official End-to-End Patram 1.5 Benchmark (GPU Required, refuses `MockReader`):**
```bash
make eval READER=transformers SPLIT=test
# or on a Linux CUDA GPU:
bash eval/run_patram_gpu.sh transformers test
```
Prints reader name, model name, prompt version, and git commit hash, and writes `results/results.json`, `results/results.md`, and `results/failures.md`.

**Deterministic Validation Engine Stress Test (CPU-only, NO LLM):**
```bash
make eval-oracle
```
Verifies rules `R1–R13` and PO matching using ground-truth synthetic JSON with planted faults (outputs strictly isolated to `results/validation_stress_test.{json,md}`).

---

## Current Verification & Benchmark Status

- **Unit & Integration Tests (`pytest -v tests/`):** **25 passed, 0 failed** (covers R1–R13 positive/negative cases, Indian normalisation, magic-byte upload guard, JSON single-repair, MockReader prohibition, FastAPI end-to-end lifecycle, and privacy-safe audit logs).
- **Synthetic Dataset (`synth/generated`, seed `20261228`):** **220 documents generated** (`100 dev` with 66 POs, `120 held-out test` with 80 POs).
- **Validation Engine Stress Test (`results/validation_stress_test.md` — NO MODEL, deterministic engine verification on 120 test docs):**
  - Silent errors (engine vs. blind auto-approve baseline): **0 / 120 (0.00%)** vs. **70 / 120 (58.33%)**
  - Planted error catch rate: **70 / 70 (100.00%)**
  - PO mismatch recall / precision: **100.00% recall** (`TP=17, FN=0`), **58.62% precision** (`FP=12`, because invoices with *other* planted faults like `line_total_error`, `grand_total_error`, `invalid_gstin`, or `unreadable_field` also legitimately disagreed with their unmodified POs)
  - Engine latency: **0.0018 s/page** (CPU)
- **Official End-to-End `bharatgenai/Patram1.5-7B` Benchmark (`results/results.json`):** **Pending GPU execution.** This development machine is CPU-only (8.27 GB RAM, no CUDA GPU), whereas native BF16 `Patram1.5-7B` requires ~18–24 GB VRAM. See [docs/MODEL_LIMITS.md](docs/MODEL_LIMITS.md) and [docs/GPU_EXECUTION.md](docs/GPU_EXECUTION.md).

---

## Security & Privacy

- File type validated strictly by **magic bytes** (`%PDF-`, PNG, JPEG) — ignores extensions.
- Maximum upload size **10 MB**, maximum PDF pages **5**.
- Random UUID storage filenames with path-traversal guards.
- Privacy-preserving audit logs store **document IDs, actors, statuses, and rule outcomes only** — never invoice contents.
- 100% synthetic data; no real personal, banking, or tax documents.

---

## License

Source code licensed under **Apache-2.0** (see [LICENSE](LICENSE)). `bharatgenai/Patram1.5-7B` weights remain under BharatGen's upstream Apache-2.0 license.
