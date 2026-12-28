"""Unified DocumentReader interface and adapters for bharatgenai/Patram1.5-7B.

Supported readers:
- TransformersReader: Native Hugging Face open-weights loader (`trust_remote_code=True`).
  Supports BF16/FP16 on 24 GB+ GPUs and optional 4-bit/8-bit bitsandbytes quantization.
- VLLMReader: OpenAI-compatible vision chat-completions client targeting a running vLLM
  server hosting `bharatgenai/Patram1.5-7B`.
- MockReader: STRICTLY for unit tests. Refused by `eval/run_eval.py` and production evaluation.

Note: BharatGen's hosted managed Patram API is currently waitlist-only (unverified); no
speculative hosted API endpoints are implemented here.
"""

from __future__ import annotations

import base64
import io
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx
from PIL import Image

from docuflow.config import Settings, get_settings


class ReaderError(RuntimeError):
    """Base error for document reading failures."""


class ReaderUnavailableError(ReaderError):
    """Raised when a configured reader cannot run in the current hardware/network environment."""


@dataclass
class ReaderResponse:
    text: str
    reader_name: str
    model_name: str
    latency_seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class DocumentReader(ABC):
    """Common interface for Patram 1.5 document reading backends."""

    reader_name: str
    model_name: str
    is_mock: bool = False

    @abstractmethod
    def read_pages(self, images: list[Image.Image], prompt: str) -> ReaderResponse:
        """Read one or more document page images using the supplied prompt."""

    def repair_json(self, malformed_output: str, repair_prompt_template: str) -> ReaderResponse:
        """Repair malformed JSON output using a text-only pass."""
        prompt = repair_prompt_template.replace("{raw_output}", malformed_output)
        return self.read_pages([], prompt)

    def metadata(self) -> dict[str, Any]:
        return {
            "reader_name": self.reader_name,
            "model_name": self.model_name,
            "is_mock": self.is_mock,
        }


class TransformersReader(DocumentReader):
    """Local Hugging Face Transformers backend for bharatgenai/Patram1.5-7B.

    Architecture notes (verified from HF model card):
    - Vision encoder: google/siglip2-so400m-patch14-384
    - Language decoder: allenai/Olmo-3-7B-Instruct
    - ~7.8B params, BF16 weights ~15-16 GB, recommended VRAM ~18-24 GB
    - Requires trust_remote_code=True
    """

    def __init__(
        self,
        model_id: str | None = None,
        dtype: str | None = None,
        device_map: str | None = None,
        max_new_tokens: int | None = None,
        trust_remote_code: bool | None = None,
        quantization: str | None = None,
        hf_token: str | None = None,
    ) -> None:
        settings = get_settings()
        self.reader_name = "TransformersReader"
        self.model_name = model_id or settings.patram_model_id
        self.dtype_name = (dtype or settings.patram_dtype).lower()
        self.device_map = device_map or settings.patram_device_map
        self.max_new_tokens = max_new_tokens or settings.patram_max_new_tokens
        self.trust_remote_code = (
            settings.patram_trust_remote_code if trust_remote_code is None else trust_remote_code
        )
        self.quantization = (quantization or settings.patram_quantization).lower()
        self.hf_token = hf_token if hf_token is not None else settings.hf_token
        self._processor: Any = None
        self._model: Any = None

    def _resolve_torch_dtype(self) -> Any:
        import torch

        if self.dtype_name in {"bf16", "bfloat16"}:
            return torch.bfloat16
        if self.dtype_name in {"fp16", "float16"}:
            return torch.float16
        return torch.float32

    def _load(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise ReaderUnavailableError(
                "PyTorch / Transformers are not installed in this environment. "
                "Local Patram 1.5 inference requires a CUDA GPU host with the full "
                "requirements installed, or set DOCUFLOW_READER=vllm and VLLM_BASE_URL "
                "to connect to a running Patram 1.5 vLLM server."
            ) from exc

        if not torch.cuda.is_available() and self.quantization in {"4bit", "8bit"}:
            raise ReaderUnavailableError(
                f"Quantization mode {self.quantization!r} requires a CUDA GPU, but none was detected."
            )

        kwargs: dict[str, Any] = {
            "trust_remote_code": self.trust_remote_code,
            "device_map": self.device_map if torch.cuda.is_available() else "cpu",
        }
        if self.hf_token:
            kwargs["token"] = self.hf_token

        if self.quantization in {"4bit", "8bit"}:
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:
                raise ReaderUnavailableError(
                    "bitsandbytes quantization requested, but BitsAndBytesConfig is unavailable."
                ) from exc
            compute_dtype = (
                torch.bfloat16
                if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
                else torch.float16
            )
            if self.quantization == "4bit":
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    # Keep vision encoder, multimodal projector, and lm_head unquantized
                    # to preserve OCR precision and avoid bitsandbytes Byte/LayerNorm errors.
                    llm_int8_skip_modules=["vision_tower", "projector", "lm_head"],
                )
            else:
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_8bit=True,
                    llm_int8_skip_modules=["vision_tower", "projector", "lm_head"],
                )
            kwargs["torch_dtype"] = compute_dtype
        else:
            kwargs["torch_dtype"] = self._resolve_torch_dtype()

        try:
            self._processor = AutoProcessor.from_pretrained(
                self.model_name,
                trust_remote_code=self.trust_remote_code,
                token=self.hf_token,
            )
            try:
                self._model = AutoModelForImageTextToText.from_pretrained(self.model_name, **kwargs)
            except TypeError:
                # transformers v5+ may prefer `dtype` over `torch_dtype`
                if "torch_dtype" in kwargs:
                    kwargs["dtype"] = kwargs.pop("torch_dtype")
                self._model = AutoModelForImageTextToText.from_pretrained(self.model_name, **kwargs)
            except ValueError as val_exc:
                try:
                    from transformers import AutoModelForVision2Seq

                    self._model = AutoModelForVision2Seq.from_pretrained(self.model_name, **kwargs)
                except ImportError:
                    raise val_exc
            self._model.eval()
        except Exception as exc:
            raise ReaderUnavailableError(
                f"Failed to load {self.model_name} via Transformers: {exc}"
            ) from exc

    def read_pages(self, images: list[Image.Image], prompt: str) -> ReaderResponse:
        self._load()
        import torch
        t0 = time.perf_counter()

        content: list[dict[str, Any]] = []
        rgb_images: list[Image.Image] = [img.convert("RGB") for img in images]
        for img in rgb_images:
            content.append({"type": "image", "image": img})
        content.append({"type": "text", "text": prompt})

        messages = [{"role": "user", "content": content}]
        text_prompt = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        proc_kwargs: dict[str, Any] = {
            "text": [text_prompt],
            "padding": True,
            "return_tensors": "pt",
        }
        if rgb_images:
            proc_kwargs["images"] = rgb_images

        inputs = self._processor(**proc_kwargs)
        model_device = getattr(self._model, "device", None)
        model_dtype = getattr(self._model, "dtype", None)
        # Quantized models (bitsandbytes 4-bit/8-bit) often report model.dtype == torch.uint8 ("Byte").
        # Never cast floating-point vision tensors (patches) to an integer dtype!
        target_dtype = (
            model_dtype
            if (model_dtype is not None and getattr(model_dtype, "is_floating_point", False))
            else None
        )
        if target_dtype is None:
            for mod in (getattr(getattr(self._model, "model", None), "vision_tower", None), self._model):
                if mod is None:
                    continue
                for param in mod.parameters():
                    if param.is_floating_point():
                        target_dtype = param.dtype
                        break
                if target_dtype is not None:
                    break
        if target_dtype is None and self.quantization in {"4bit", "8bit"}:
            target_dtype = (
                torch.bfloat16
                if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
                else torch.float16
            )

        moved: dict[str, Any] = {}
        for k, v in inputs.items():
            if hasattr(v, "to"):
                if model_device is not None and v.is_floating_point() and target_dtype is not None:
                    moved[k] = v.to(device=model_device, dtype=target_dtype)
                elif model_device is not None:
                    moved[k] = v.to(device=model_device)
                else:
                    moved[k] = v
            else:
                moved[k] = v
        inputs = moved
        input_len = int(inputs["input_ids"].shape[1])

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        generated = output_ids[:, input_len:]
        decoded = self._processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
        latency = time.perf_counter() - t0
        return ReaderResponse(
            text=decoded,
            reader_name=self.reader_name,
            model_name=self.model_name,
            latency_seconds=round(latency, 4),
            prompt_tokens=input_len,
            completion_tokens=int(generated.shape[1]),
        )


class VLLMReader(DocumentReader):
    """OpenAI-compatible vision client for a self-hosted vLLM server running Patram 1.5."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model_id: str | None = None,
        max_new_tokens: int | None = None,
        timeout_seconds: int | None = None,
    ) -> None:
        settings = get_settings()
        self.reader_name = "VLLMReader"
        self.base_url = (base_url or settings.vllm_base_url).rstrip("/")
        self.api_key = api_key if api_key is not None else settings.vllm_api_key
        self.model_name = model_id or settings.patram_model_id
        self.max_new_tokens = max_new_tokens or settings.patram_max_new_tokens
        self.timeout_seconds = timeout_seconds or settings.vllm_timeout_seconds

    @staticmethod
    def _encode_image_data_url(image: Image.Image) -> str:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"

    def read_pages(self, images: list[Image.Image], prompt: str) -> ReaderResponse:
        t0 = time.perf_counter()
        content: list[dict[str, Any]] = []
        for img in images:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": self._encode_image_data_url(img)},
                }
            )
        content.append({"type": "text", "text": prompt})

        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": self.max_new_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise ReaderUnavailableError(
                f"Could not reach vLLM server at {self.base_url}/chat/completions: {exc}"
            ) from exc

        try:
            text = data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, AttributeError) as exc:
            raise ReaderError(f"Unexpected vLLM response structure: {data}") from exc

        usage = data.get("usage") or {}
        latency = time.perf_counter() - t0
        return ReaderResponse(
            text=text,
            reader_name=self.reader_name,
            model_name=self.model_name,
            latency_seconds=round(latency, 4),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )


class MockReader(DocumentReader):
    """Deterministic stub strictly for automated unit tests.

    MUST NEVER be used for official benchmarks or `make eval`.
    """

    is_mock = True

    def __init__(
        self,
        responses: list[str] | None = None,
        handler: Callable[[list[Image.Image], str], str] | None = None,
        model_name: str = "mock-patram-unit-test",
    ) -> None:
        self.reader_name = "MockReader"
        self.model_name = model_name
        self._responses = list(responses or [])
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def read_pages(self, images: list[Image.Image], prompt: str) -> ReaderResponse:
        t0 = time.perf_counter()
        self.calls.append({"num_images": len(images), "prompt": prompt})
        if self._handler is not None:
            text = self._handler(images, prompt)
        elif self._responses:
            text = self._responses.pop(0)
        else:
            raise ReaderError("MockReader has no configured response.")
        return ReaderResponse(
            text=text,
            reader_name=self.reader_name,
            model_name=self.model_name,
            latency_seconds=round(time.perf_counter() - t0, 4),
        )


def build_reader(reader_type: str | None = None, settings: Settings | None = None, allow_mock: bool = False) -> DocumentReader:
    """Factory creating the configured DocumentReader backend."""
    cfg = settings or get_settings()
    chosen = (reader_type or cfg.reader_type).strip().lower()
    if chosen == "transformers":
        return TransformersReader(
            model_id=cfg.patram_model_id,
            dtype=cfg.patram_dtype,
            device_map=cfg.patram_device_map,
            max_new_tokens=cfg.patram_max_new_tokens,
            trust_remote_code=cfg.patram_trust_remote_code,
            quantization=cfg.patram_quantization,
            hf_token=cfg.hf_token,
        )
    if chosen == "vllm":
        return VLLMReader(
            base_url=cfg.vllm_base_url,
            api_key=cfg.vllm_api_key,
            model_id=cfg.patram_model_id,
            max_new_tokens=cfg.patram_max_new_tokens,
            timeout_seconds=cfg.vllm_timeout_seconds,
        )
    if chosen == "mock":
        if not allow_mock:
            raise ValueError(
                "MockReader is strictly prohibited outside unit tests. "
                "Use 'transformers' or 'vllm' backed by bharatgenai/Patram1.5-7B."
            )
        return MockReader()
    raise ValueError(f"Unknown reader type: {chosen!r}. Expected 'transformers' or 'vllm'.")
