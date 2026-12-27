# Running Official Patram 1.5 Evaluation on a GPU Host

Because `bharatgenai/Patram1.5-7B` (~7.8B params, ~15–16 GB BF16 weights) requires **18–24 GB VRAM** for native BF16 inference (and CUDA VRAM even for 4-bit quantization), follow these steps on a Linux GPU instance (e.g., A10G, L4, RTX 3090, RTX 4090, A100, or Colab/Kaggle GPU).

## Option A — Native Hugging Face Transformers (`TransformersReader`)

```bash
git clone <your-repo-url>
cd docuflow-india
bash eval/run_patram_gpu.sh transformers test
```

For lower-VRAM GPUs (experimental):
```bash
export PATRAM_QUANTIZATION=4bit
python -m eval.run_eval --reader transformers --split test --dataset-dir synth/generated --out-dir results
```

## Option B — vLLM OpenAI-Compatible Server (`VLLMReader`)

Terminal 1:
```bash
vllm serve bharatgenai/Patram1.5-7B --trust-remote-code --port 8000
```

Terminal 2:
```bash
export DOCUFLOW_READER=vllm
export VLLM_BASE_URL=http://localhost:8000/v1
python -m eval.run_eval --reader vllm --split test --dataset-dir synth/generated --out-dir results
```

## Output Artifacts

`make eval` prints:
- Reader name
- Model name (`bharatgenai/Patram1.5-7B`)
- Prompt version (`extract_invoice_v1`)
- Git commit hash

And writes:
- `results/results.json`
- `results/results.md`
- `results/failures.md`

Commit those real output files back to your repository before submitting on HackerEarth.
