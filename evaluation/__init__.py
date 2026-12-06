"""Shared evaluation metrics and cross-model benchmarking utilities."""

from evaluation.metrics import (
    align_characters,
    calculate_metrics,
    char_error_rate,
    character_error_counts,
    edit_distance,
)

__all__ = [
    "align_characters",
    "calculate_metrics",
    "char_error_rate",
    "character_error_counts",
    "edit_distance",
]
