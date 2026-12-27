PYTHON ?= python
PIP ?= pip
READER ?= transformers
SPLIT ?= test
DATASET_DIR ?= synth/generated

.PHONY: install install-gpu synth seed test eval eval-oracle api ui lint clean

install:
	$(PIP) install -r requirements.txt

install-gpu:
	$(PIP) install -r requirements.txt -r requirements-gpu.txt

synth:
	$(PYTHON) -m synth.generate_dataset --seed 20261228 --dev-count 100 --test-count 120 --out-dir $(DATASET_DIR)

seed:
	$(PYTHON) -m docuflow.storage.seed_demo

test:
	$(PYTHON) -m pytest -v tests/

# Real evaluation — STRICTLY REFUSES MockReader.
eval:
	$(PYTHON) -m eval.run_eval --reader $(READER) --split $(SPLIT) --dataset-dir $(DATASET_DIR) --out-dir results

# Stress-tests deterministic validation engine R1-R13 using synthetic oracle/fault-injection inputs.
# Clearly separated from Patram 1.5 model benchmarks; writes to results/validation_stress_test.*
eval-oracle:
	$(PYTHON) -m eval.run_validation_stress --split $(SPLIT) --dataset-dir $(DATASET_DIR) --out-dir results

api:
	$(PYTHON) -m uvicorn docuflow.api.main:app --host 127.0.0.1 --port 8000 --reload

ui:
	streamlit run docuflow/ui/app.py --server.port 8501

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
