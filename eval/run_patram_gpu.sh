#!/usr/bin/env bash
# Turnkey Linux CUDA GPU evaluation script for bharatgenai/Patram1.5-7B
# Tested target: Single 24GB+ VRAM GPU (A10G / L4 / RTX 3090 / RTX 4090 / A100)
# Usage: bash eval/run_patram_gpu.sh [transformers|vllm] [test|dev]
set -euo pipefail

READER="${1:-transformers}"
SPLIT="${2:-test}"
PYTHON_BIN="$(command -v python3 || command -v python)"

if [[ "${READER}" != "transformers" && "${READER}" != "vllm" ]]; then
  echo "ERROR: Invalid reader '${READER}'. Use 'transformers' or 'vllm' (mock is forbidden)." >&2
  exit 2
fi

if [[ "${SPLIT}" != "test" && "${SPLIT}" != "dev" ]]; then
  echo "ERROR: Invalid split '${SPLIT}'. Use 'test' or 'dev'." >&2
  exit 2
fi

echo "[1/5] Checking NVIDIA GPU & CUDA availability..."
command -v nvidia-smi >/dev/null 2>&1 || { echo "ERROR: nvidia-smi not found." >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"${PYTHON_BIN}" -c "import torch; assert torch.cuda.is_available(), 'PyTorch CUDA unavailable'; print('PyTorch CUDA OK:', torch.__version__, torch.cuda.get_device_name(0))"

echo "[2/5] Installing Python dependencies (preserving existing CUDA PyTorch/vLLM)..."
"${PYTHON_BIN}" -m pip install --upgrade --quiet python-dotenv PyYAML SQLAlchemy pydantic fastapi uvicorn python-multipart httpx requests pillow pypdfium2 numpy pandas altair matplotlib streamlit pytest accelerate einops safetensors huggingface_hub
if [[ "${READER}" == "vllm" ]]; then
  VLLM_URL="${VLLM_BASE_URL:-http://localhost:8000/v1}"
  echo "[3/5] Verifying reachable vLLM endpoint at ${VLLM_URL}/models..."
  "${PYTHON_BIN}" -c "import urllib.request; urllib.request.urlopen('${VLLM_URL}/models', timeout=10).read(); print('vLLM endpoint reachable.')"
else
  echo "[3/5] Checking transformers & optional quantization libraries..."
  "${PYTHON_BIN}" -c "import transformers; print('transformers:', transformers.__version__)"
  if [[ "${PATRAM_QUANTIZATION:-none}" == "4bit" || "${PATRAM_QUANTIZATION:-none}" == "8bit" ]]; then
    "${PYTHON_BIN}" -m pip install --quiet bitsandbytes
  fi
fi

echo "[4/5] Ensuring reproducible synthetic dataset exists (seed 20261228)..."
if [[ ! -f "synth/generated/${SPLIT}/manifest.jsonl" ]] || [[ ! -d "synth/generated/${SPLIT}/images" ]]; then
  "${PYTHON_BIN}" -m synth.generate_dataset --seed 20261228 --dev-count 100 --test-count 120 --out-dir synth/generated
else
  echo "Dataset synth/generated/${SPLIT} already present (skipping regeneration)."
fi

echo "[5/5] Running official Patram 1.5 evaluation (reader=${READER}, split=${SPLIT})..."
"${PYTHON_BIN}" -m eval.run_eval --reader "${READER}" --split "${SPLIT}" --dataset-dir synth/generated --out-dir results

echo "Done! Official results written to results/results.json, results/results.md, results/failures.md"
