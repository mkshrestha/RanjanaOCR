"""Dependency-free Unicode text normalization shared across pipelines and metrics."""

from __future__ import annotations

import unicodedata
from typing import Literal, cast


def normalize_text(text: str, form: str = "NFC", strip_edges: bool = True) -> str:
    """Normalize Unicode representation and optionally strip leading/trailing whitespace."""
    normalized = unicodedata.normalize(cast(Literal["NFC", "NFD", "NFKC", "NFKD"], form), text)
    return normalized.strip() if strip_edges else normalized
