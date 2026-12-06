# Shared Evaluation & Benchmarking

This directory provides unified, normalization-consistent evaluation metrics and cross-architecture benchmarking utilities shared by both **CRNN** and **TrOCR**.

## Files

- `metrics.py` — Unicode-normalized edit distance, macro/micro CER, macro/micro WER, exact-match accuracy, `1 - micro_cer` character accuracy, and Levenshtein character confusion alignment.
- `benchmark.py` — Side-by-side comparison utility that aggregates `metrics.json` (and optional `predictions.csv`) from CRNN and TrOCR evaluation runs into `outputs/benchmarks/`.

## Metric Conventions

1. All references and predictions are normalized using `utils.text.normalize_text` (`NFC` Unicode normalization and edge-whitespace stripping by default).
2. `cer` and `wer` are macro-averaged across samples; `micro_cer` and `micro_wer` divide total edit operations by total reference characters/words.
3. For fair head-to-head comparison between CRNN and TrOCR, evaluate both models on the same held-out test split from `datasets/splits/shared_splits.csv`.

## Running a Comparison

```bash
python -m evaluation.benchmark \
    --run crnn=outputs/crnn/evaluations/test/metrics.json \
    --run trocr=outputs/trocr/evaluations/test/metrics.json \
    --output-dir outputs/benchmarks/test_comparison
```
