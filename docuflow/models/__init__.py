"""Document reader adapters for BharatGen Patram 1.5 7B."""

from docuflow.models.patram_client import (
    DocumentReader,
    MockReader,
    ReaderError,
    ReaderUnavailableError,
    TransformersReader,
    VLLMReader,
    build_reader,
)

__all__ = [
    "DocumentReader",
    "MockReader",
    "ReaderError",
    "ReaderUnavailableError",
    "TransformersReader",
    "VLLMReader",
    "build_reader",
]
