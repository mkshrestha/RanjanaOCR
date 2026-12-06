"""Normalization-consistent CER/WER and character-level error analysis shared across models."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import Iterable

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.text import normalize_text  # noqa: E402


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    """Compute Levenshtein edit distance between two token sequences."""
    previous = list(range(len(hypothesis) + 1))
    for row, ref_token in enumerate(reference, start=1):
        current = [row] + [0] * len(hypothesis)
        for col, hyp_token in enumerate(hypothesis, start=1):
            current[col] = min(
                previous[col] + 1,
                current[col - 1] + 1,
                previous[col - 1] + (ref_token != hyp_token),
            )
        previous = current
    return previous[-1]


def char_error_rate(
    pred: str,
    ref: str,
    normalization: str = "NFC",
    strip_edges: bool = True,
) -> float:
    """Single-sample character error rate after consistent Unicode normalization."""
    ref_norm = normalize_text(ref, normalization, strip_edges)
    pred_norm = normalize_text(pred, normalization, strip_edges)
    if len(ref_norm) == 0:
        return 0.0 if len(pred_norm) == 0 else 1.0
    return edit_distance(list(ref_norm), list(pred_norm)) / len(ref_norm)


def align_characters(reference: str, hypothesis: str) -> list[tuple[str | None, str | None]]:
    """Return a deterministic Levenshtein alignment for character confusion accounting."""
    rows, cols = len(reference), len(hypothesis)
    table = [[0] * (cols + 1) for _ in range(rows + 1)]
    back = [[""] * (cols + 1) for _ in range(rows + 1)]
    for i in range(1, rows + 1):
        table[i][0], back[i][0] = i, "delete"
    for j in range(1, cols + 1):
        table[0][j], back[0][j] = j, "insert"
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            substitution = table[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1])
            deletion = table[i - 1][j] + 1
            insertion = table[i][j - 1] + 1
            value = min(substitution, deletion, insertion)
            table[i][j] = value
            back[i][j] = (
                "diagonal"
                if substitution == value
                else ("delete" if deletion == value else "insert")
            )
    aligned: list[tuple[str | None, str | None]] = []
    i, j = rows, cols
    while i or j:
        step = back[i][j]
        if step == "diagonal":
            aligned.append((reference[i - 1], hypothesis[j - 1]))
            i -= 1
            j -= 1
        elif step == "delete":
            aligned.append((reference[i - 1], None))
            i -= 1
        else:
            aligned.append((None, hypothesis[j - 1]))
            j -= 1
    return list(reversed(aligned))


def character_error_counts(
    references: Iterable[str],
    predictions: Iterable[str],
    normalization: str = "NFC",
    strip_edges: bool = True,
) -> Counter:
    """Aggregate character-level substitutions, insertions (<INS>), and deletions (<DEL>)."""
    counts: Counter = Counter()
    for reference, prediction in zip(references, predictions):
        ref_norm = normalize_text(reference, normalization, strip_edges)
        pred_norm = normalize_text(prediction, normalization, strip_edges)
        for actual, predicted in align_characters(ref_norm, pred_norm):
            if actual != predicted:
                counts[
                    (
                        actual if actual is not None else "<INS>",
                        predicted if predicted is not None else "<DEL>",
                    )
                ] += 1
    return counts


def calculate_metrics(
    references: list[str],
    predictions: list[str],
    normalization: str = "NFC",
    strip_edges: bool = True,
) -> dict[str, float | int]:
    """Compute macro/micro CER, macro/micro WER, exact-match accuracy, and totals."""
    if len(references) != len(predictions):
        raise ValueError("references and predictions must have equal lengths")
    if not references:
        raise ValueError("Cannot evaluate an empty sample list")
    refs = [normalize_text(text, normalization, strip_edges) for text in references]
    preds = [normalize_text(text, normalization, strip_edges) for text in predictions]
    char_dists = [edit_distance(list(ref), list(pred)) for ref, pred in zip(refs, preds)]
    word_refs = [ref.split() for ref in refs]
    word_preds = [pred.split() for pred in preds]
    word_dists = [edit_distance(ref, pred) for ref, pred in zip(word_refs, word_preds)]
    total_ref_chars = sum(map(len, refs))
    total_ref_words = sum(map(len, word_refs))
    macro_cer = sum(
        (distance / len(ref)) if ref else (0.0 if distance == 0 else 1.0)
        for distance, ref in zip(char_dists, refs)
    ) / len(refs)
    macro_wer = sum(
        (distance / len(ref)) if ref else (0.0 if distance == 0 else 1.0)
        for distance, ref in zip(word_dists, word_refs)
    ) / len(refs)
    micro_cer = sum(char_dists) / total_ref_chars if total_ref_chars else float(sum(char_dists) > 0)
    micro_wer = sum(word_dists) / total_ref_words if total_ref_words else float(sum(word_dists) > 0)
    exact = sum(ref == pred for ref, pred in zip(refs, preds))
    return {
        "samples": len(refs),
        "cer": macro_cer,
        "micro_cer": micro_cer,
        "wer": macro_wer,
        "micro_wer": micro_wer,
        "exact_match_accuracy": exact / len(refs),
        "exact_matches": exact,
        "character_accuracy_1_minus_micro_cer": 1.0 - micro_cer,
        "reference_characters": total_ref_chars,
        "reference_words": total_ref_words,
    }
