#!/usr/bin/env bash
# Turnkey Linux CUDA GPU evaluation script for bharatgenai/Patram1.5-7B
# Tested target: Single 24GB+ VRAM GPU (A10G / L4 / RTX 3090 / RTX 4090 / A100)
# Usage: bash eval/run_patram_gpu.sh [transformers|vllm] [test|dev]
set -euo pipefail

READER="${1:-transformers}"
SPLIT="${2:-test}"

echo "[1/4] Checking GPU availability..."
nvidia-smi

echo "[2/4] Installing dependencies..."
pip install -r requirements.txt -r requirements-gpu.txt

echo "[3/4] Generating reproducible synthetic dataset (seed 20261228)..."
python -m synth.generate_dataset --seed 20261228 --dev-count 100 --test-count 120 --out-dir synth/generated

echo "[4/4] Running official Patram 1.5 evaluation (reader=${READER}, split=${SPLIT})..."
if [[ "${READER}" == "vllm" ]]; then
  echo "Ensure vLLM server is running: vllm serve bharatgenai/Patram1.5-7B --trust-remote-code --port 8000"
fi
python -m eval.run_eval --reader "${READER}" --split "${SPLIT}" --dataset-dir synth/generated --out-dir results

echo "Done! Official results written to results/results.json, results/results.md, results/failures.md"
