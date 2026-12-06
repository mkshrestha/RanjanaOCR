"""Tests for shared evaluation metrics and cross-model benchmark comparison."""

from __future__ import annotations

import csv
import json

from evaluation.benchmark import compare_runs, render_markdown_report
from evaluation.metrics import (
    calculate_metrics,
    char_error_rate,
    character_error_counts,
    edit_distance,
)


def test_metrics_calculations():
    assert edit_distance(list("abc"), list("axc")) == 1
    assert char_error_rate("kṛṣṇa", "kṛṣṇa") == 0.0
    assert char_error_rate(" a\u0304 ", "ā") == 0.0

    summary = calculate_metrics(["kṛṣṇa", "sāsa"], ["kṛṣṇa", "sasa"])
    assert summary["samples"] == 2
    assert summary["exact_matches"] == 1
    assert summary["exact_match_accuracy"] == 0.5
    assert summary["cer"] > 0.0
    assert summary["wer"] == 0.5

    confusions = character_error_counts(["sāsa"], ["sasa"])
    assert confusions[("ā", "a")] == 1


def test_benchmark_comparison(tmp_path):
    crnn_dir = tmp_path / "crnn_eval"
    trocr_dir = tmp_path / "trocr_eval"
    crnn_dir.mkdir()
    trocr_dir.mkdir()

    (crnn_dir / "metrics.json").write_text(
        json.dumps(
            {
                "split": "test",
                "samples": 2,
                "cer": 0.125,
                "micro_cer": 0.1,
                "wer": 0.5,
                "micro_wer": 0.5,
                "exact_match_accuracy": 0.5,
                "character_accuracy_1_minus_micro_cer": 0.9,
                "mean_inference_seconds_per_sample": 0.01,
            }
        ),
        encoding="utf-8",
    )
    (trocr_dir / "metrics.json").write_text(
        json.dumps(
            {
                "split": "test",
                "samples": 2,
                "cer": 0.0,
                "micro_cer": 0.0,
                "wer": 0.0,
                "micro_wer": 0.0,
                "exact_match_accuracy": 1.0,
                "character_accuracy_1_minus_micro_cer": 1.0,
                "mean_inference_seconds_per_sample": 0.05,
            }
        ),
        encoding="utf-8",
    )

    for folder, preds in ((crnn_dir, ["kṛṣṇa", "sasa"]), (trocr_dir, ["kṛṣṇa", "sāsa"])):
        with (folder / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["image_path", "reference", "prediction", "exact_match"]
            )
            writer.writeheader()
            writer.writerow(
                {
                    "image_path": "words/1.png",
                    "reference": "kṛṣṇa",
                    "prediction": preds[0],
                    "exact_match": str(preds[0] == "kṛṣṇa"),
                }
            )
            writer.writerow(
                {
                    "image_path": "words/2.png",
                    "reference": "sāsa",
                    "prediction": preds[1],
                    "exact_match": str(preds[1] == "sāsa"),
                }
            )

    report = compare_runs(
        [("crnn", crnn_dir / "metrics.json"), ("trocr", trocr_dir / "metrics.json")]
    )
    assert len(report["runs"]) == 2
    assert len(report["pairwise_agreement"]) == 1
    pair = report["pairwise_agreement"][0]
    assert pair["both_correct"] == 1
    assert pair["trocr_only_correct"] == 1
    assert pair["crnn_only_correct"] == 0

    md = render_markdown_report(report)
    assert "crnn" in md and "trocr" in md
