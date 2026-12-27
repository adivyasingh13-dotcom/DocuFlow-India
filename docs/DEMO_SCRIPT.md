# DocuFlow India — 3-Minute Demo Script

**Track:** BharatGen Patram Innovision 2026 | Track 3 — Zero Silent Errors  
**Target Duration:** ~2 minutes 55 seconds

---

## [0:00 – 0:25] 1. The Problem: Silent Errors Are Worse Than No Answer
- **Visual:** Open DocuFlow India **Dashboard**.
- **Narration:** "Indian SMEs and enterprises process millions of GST invoices every month. Ordinary AI extraction models make confident-looking mistakes — a wrong quantity, an extra zero, a bad GSTIN, or a duplicate bill — and silently auto-approve them. In finance, a **silent error** is far more dangerous than admitting uncertainty. DocuFlow India solves this with **Zero Silent Errors**."

## [0:25 – 0:55] 2. Genuine Patram 1.5 Extraction & Upload
- **Visual:** Switch to **Upload Documents** page. Show a synthetic invoice (`PO-2026-CHAIRS` — Office Chairs, **120 units** @ ₹2,000, total ₹2,83,200). Explain the backend runs `bharatgenai/Patram1.5-7B` via `TransformersReader` or `VLLMReader` on a GPU host, with content-based file validation (magic bytes, 10 MB, 5-page cap) and `prompts/extract_invoice_v1.txt` requesting strict JSON + `ABSTAIN`.
- **Narration:** "First, DocuFlow validates the upload by magic bytes and renders pages via `pypdfium2`. Then BharatGen's open-weight **Patram 1.5-7B** reads the invoice image into strict JSON — instructed never to guess or recalculate, and to output `ABSTAIN` whenever a field is blurred or obscured. If JSON fails to parse, a single repair prompt runs; otherwise it marks `EXTRACTION_FAILED`."

## [0:55 – 1:35] 3. Deterministic Validation (R1–R13) & Planted PO Mismatch
- **Visual:** Navigate to **Processing Results** → **Validation Centre** → **PO Matching**.
- **Narration:** "Next, we **never** let the language model check its own math. Pure Python normalises Indian numbers like `1,23,456.00`, validates mod-36 GSTIN check characters, checks GST slabs, blocks duplicates, and compares the invoice line-by-line against the SQLite Purchase Order database. Notice this invoice is mathematically consistent internally — `R1` through `R5` all pass! Yet **`R11` catches a planted PO mismatch**: the Purchase Order authorized **100 Office Chairs** (₹2,00,000 taxable), while the invoice bills **120 Office Chairs** (₹2,40,000 taxable) — a **+20 unit discrepancy**. So the system blocks auto-approval and sets **`NEEDS_REVIEW`**."

## [1:35 – 2:05] 4. Human Review & Audit Trail
- **Visual:** Open **Human Review** page. Show side-by-side original document preview, discrepancy explanation, edit form, reviewer ID, decision (`REJECT` or `APPROVE`), and notes. Then briefly open **Document History** and click **Export CSV**.
- **Narration:** "The reviewer inspects the original scan right next to the exact plain-English mismatch explanation, logs a timestamped decision with reviewer attribution, and exports clean CSV or JSON. Our audit log records only document IDs and rule outcomes — never sensitive invoice contents."

## [2:05 – 2:40] 5. Evaluation Results & Reproducibility
- **Visual:** Open **Analytics** page (and show terminal `results/results.md` / `results/validation_stress_test.md` depending on GPU run completion).
- **Narration:** "To evaluate honestly, `make eval` strictly refuses `MockReader` and prints the reader, model, prompt version, and git commit hash. We generate **220 reproducible synthetic invoices** (`100 dev / 120 held-out test`, seed `20261228`) spanning 3 templates, realistic scan degradations, and planted errors across all 13 rules — comparing DocuFlow directly against a baseline that uses the same Patram outputs without deterministic validation."
- *(Note during recording: clearly state exact numbers from your actual GPU `results/results.json` run — never quote mock or stress-test numbers as model accuracy!)*

## [2:40 – 3:00] 6. Closing Impact
- **Visual:** Show **About DocuFlow** / repo README.
- **Narration:** "DocuFlow India turns BharatGen Patram 1.5 from a capable document reader into a trustworthy financial verification system — Apache-2.0 open source, reproducible in one command, and built for Zero Silent Errors across India."
