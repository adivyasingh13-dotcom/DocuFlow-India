"""Centralised configuration loader for DocuFlow India."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class Settings:
    """Environment-backed runtime settings (no secrets hard-coded)."""

    def __init__(self) -> None:
        self.base_dir: Path = BASE_DIR
        self.reader_type: str = os.getenv("DOCUFLOW_READER", "transformers").strip().lower()
        self.patram_model_id: str = os.getenv("PATRAM_MODEL_ID", "bharatgenai/Patram1.5-7B").strip()
        self.patram_dtype: str = os.getenv("PATRAM_DTYPE", "bfloat16").strip().lower()
        self.patram_device_map: str = os.getenv("PATRAM_DEVICE_MAP", "auto").strip()
        self.patram_max_new_tokens: int = int(os.getenv("PATRAM_MAX_NEW_TOKENS", "2048"))
        self.patram_trust_remote_code: bool = (
            os.getenv("PATRAM_TRUST_REMOTE_CODE", "true").strip().lower() in {"1", "true", "yes"}
        )
        self.patram_quantization: str = os.getenv("PATRAM_QUANTIZATION", "none").strip().lower()
        self.hf_token: str | None = os.getenv("HF_TOKEN") or None

        self.vllm_base_url: str = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1").rstrip("/")
        self.vllm_api_key: str = os.getenv("VLLM_API_KEY", "EMPTY")
        self.vllm_timeout_seconds: int = int(os.getenv("VLLM_TIMEOUT_SECONDS", "120"))

        db_url = os.getenv("DOCUFLOW_DB_URL", f"sqlite:///{(BASE_DIR / 'data' / 'docuflow.db').as_posix()}")
        if db_url.startswith("sqlite:///./"):
            rel = db_url.removeprefix("sqlite:///./")
            db_url = f"sqlite:///{(BASE_DIR / rel).as_posix()}"
        self.db_url: str = db_url

        self.upload_dir: Path = _resolve_path(os.getenv("DOCUFLOW_UPLOAD_DIR", "./data/uploads"))
        self.gst_config_path: Path = _resolve_path(os.getenv("DOCUFLOW_GST_CONFIG", "./config/gst.yaml"))
        self.prompt_path: Path = _resolve_path(os.getenv("DOCUFLOW_PROMPT_PATH", "./prompts/extract_invoice_v1.txt"))
        self.repair_prompt_path: Path = _resolve_path(
            os.getenv("DOCUFLOW_REPAIR_PROMPT_PATH", "./prompts/repair_json_v1.txt")
        )
        self.results_dir: Path = _resolve_path(os.getenv("DOCUFLOW_RESULTS_DIR", "./results"))

        self.api_host: str = os.getenv("DOCUFLOW_API_HOST", "127.0.0.1")
        self.api_port: int = int(os.getenv("DOCUFLOW_API_PORT", "8000"))
        self.log_level: str = os.getenv("DOCUFLOW_LOG_LEVEL", "INFO").upper()
        self.cors_origins: list[str] = [
            o.strip()
            for o in os.getenv("DOCUFLOW_CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501").split(",")
            if o.strip()
        ]
        self.api_key: str | None = os.getenv("DOCUFLOW_API_KEY") or None

        self.upload_dir.mkdir(parents=True, exist_ok=True)
        (BASE_DIR / "data").mkdir(parents=True, exist_ok=True)


def _resolve_path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (BASE_DIR / p).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


@lru_cache(maxsize=4)
def load_gst_config(path: str | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else get_settings().gst_config_path
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_prompt_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()
