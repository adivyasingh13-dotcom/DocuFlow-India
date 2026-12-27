# Model Limits, Hardware Verification & Honest Disclosures

## 1. Official Model & Platform Verification

Verified on 27 December 2026 against public documentation and Hugging Face model details:

- **Model ID:** `bharatgenai/Patram1.5-7B`
- **License:** Apache-2.0 (open weights on Hugging Face and AIKosh)
- **Architecture:** ~7.8B total parameters combining `google/siglip2-so400m-patch14-384` (vision encoder) and `allenai/Olmo-3-7B-Instruct` (language decoder), up to 32,768 token context.
- **Custom Code:** Requires `trust_remote_code=True` in both Hugging Face `transformers` and `vLLM`.
- **Hosted Managed API:** BharatGen's official website lists managed API access via waitlist; no public stable REST endpoint was verified. Accordingly, **DocuFlow India does not invent or stub fake hosted API endpoints**. It implements official open-weights execution via `TransformersReader` and `VLLMReader`.
- **Vision Studio:** Available interactively at `https://playground.bharatgen.com/vision/studio/build` for OCR 3.0, parsing, and key-value exploration.

## 2. Hardware Requirements vs. Development Environment

| Execution Mode | Approximate Weight / VRAM Footprint | Notes |
| :--- | :--- | :--- |
| Native `bfloat16` (`TransformersReader`) | ~15–16 GB weights / **~18–24 GB VRAM** | Recommended single GPU: A10G, L4, RTX 3090, RTX 4090, A100 |
| `vLLM` serving (`VLLMReader`) | **~24 GB+ VRAM** recommended | Launch with `vllm serve bharatgenai/Patram1.5-7B --trust-remote-code` |
| 8-bit quantized | ~8.4 GB VRAM | Experimental via `bitsandbytes` (`PATRAM_QUANTIZATION=8bit`) |
| 4-bit quantized (NF4 / MLX) | ~4.5–5.0 GB VRAM | Experimental via `bitsandbytes` (`PATRAM_QUANTIZATION=4bit`) |

**Local development host used in this session:**
- OS: Windows 11 (12 CPU cores, 86.03 GB free disk)
- RAM: 8.27 GB total (~0.78 GB available)
- GPU: **None** (`torch 2.14.0+cpu`, `cuda: False`)

Because native BF16 execution requires 18–24 GB VRAM (and even 4-bit NF4 requires CUDA VRAM), **`bharatgenai/Patram1.5-7B` inference was NOT executed on this CPU-only machine.** Official end-to-end Patram 1.5 benchmark results (`results/results.json`) must be generated on a CUDA GPU host using:

```bash
bash eval/run_patram_gpu.sh transformers test
```

## 3. Evaluation & Benchmark Limitations

- **Zero Fabricated Scores:** `eval/run_eval.py` strictly refuses `MockReader` (exits with status `2`). Validation stress tests using ground-truth synthetic JSON are stored separately in `results/validation_stress_test.{json,md}` with an explicit disclaimer.
- **Synthetic Domain Gap:** The 220-document dataset (`synth/generated`, seed `20261228`) covers 3 digital templates, simulated degradations (rotation ±5°, blur, JPEG compression, low-res, stamps, cropping), and transliterated names. Real-world Indian invoices also include handwritten challans, crumpled thermal receipts, multi-page annexures, complex discount columns, TDS/cess rows, and full Indic script fonts.
- **PDF Renderer Fallback:** `requirements.txt` specifies `pypdfium2` as the primary PDF renderer; `docuflow/pipeline/renderer.py` falls back cleanly to `PyMuPDF` (`fitz`) with a warning log if `pypdfium2` is unavailable.
- **Devanagari Rendering in Synthetic Set:** Standard Windows/Linux fallback TrueType fonts may omit Indic glyphs; synthetic generator strips non-Latin glyphs on Pillow fallback fonts to prevent missing-box artifacts, while retaining full Unicode names inside ground-truth JSON and supporting UTF-8 Indic descriptions throughout the pipeline and validator.

## 4. Abstention Reliability

- Patram 1.5 supports prompt-controlled abstention, and `prompts/extract_invoice_v1.txt` explicitly asks for `"ABSTAIN"` on unreadable or obscured fields.
- However, **model abstention calibration cannot be verified until `make eval` executes on real Patram 1.5 weights** across the degraded held-out test set. That is why DocuFlow India treats abstention as a *bonus* signal on top of hard deterministic checks (R1–R13), never as the sole safety mechanism.

## 5. Actual Failures

- End-to-end Patram 1.5 failure log (`results/failures.md`) is **pending GPU execution**.
- Validation-engine fault-injection failures (if any) are tracked separately in `results/validation_stress_test.json`.
