"""Compare CRNN and TrOCR evaluation reports side-by-side."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.config import load_json_config, save_json  # noqa: E402
from utils.paths import get_project_root, resolve_project_path  # noqa: E402

METRIC_COLUMNS = (
    ("samples", "Samples", "{:d}"),
    ("cer", "Macro CER", "{:.4f}"),
    ("micro_cer", "Micro CER", "{:.4f}"),
    ("wer", "Macro WER", "{:.4f}"),
    ("micro_wer", "Micro WER", "{:.4f}"),
    ("exact_match_accuracy", "Exact Match", "{:.4f}"),
    ("character_accuracy_1_minus_micro_cer", "Char Acc (1-uCER)", "{:.4f}"),
    ("mean_inference_seconds_per_sample", "Latency (s/img)", "{:.5f}"),
)


def _format_value(value: Any, fmt: str) -> str:
    if value is None:
        return "-"
    try:
        return fmt.format(value)
    except (TypeError, ValueError):
        return str(value)


def _load_predictions_map(metrics_path: Path) -> dict[str, dict[str, str]]:
    pred_path = metrics_path.parent / "predictions.csv"
    if not pred_path.is_file():
        return {}
    with pred_path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {
            (row.get("image_path") or "").replace("\\", "/"): row
            for row in csv.DictReader(handle)
            if row.get("image_path")
        }


def compare_runs(runs: list[tuple[str, Path]]) -> dict[str, Any]:
    """Load metrics.json from each named run and compute a comparison summary."""
    entries: list[dict[str, Any]] = []
    prediction_maps: dict[str, dict[str, dict[str, str]]] = {}

    for label, metrics_path in runs:
        payload = load_json_config(metrics_path)
        entry = {"model": label, "metrics_path": str(metrics_path), **payload}
        entries.append(entry)
        pred_map = _load_predictions_map(metrics_path)
        if pred_map:
            prediction_maps[label] = pred_map

    pairwise_agreement: list[dict[str, Any]] = []
    labels = list(prediction_maps.keys())
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a, b = labels[i], labels[j]
            common = sorted(set(prediction_maps[a]) & set(prediction_maps[b]))
            if not common:
                continue
            both_correct = 0
            a_only = 0
            b_only = 0
            both_wrong = 0
            exact_agreement = 0
            for path in common:
                row_a = prediction_maps[a][path]
                row_b = prediction_maps[b][path]
                ok_a = str(row_a.get("exact_match", "")).lower() == "true"
                ok_b = str(row_b.get("exact_match", "")).lower() == "true"
                if row_a.get("prediction") == row_b.get("prediction"):
                    exact_agreement += 1
                if ok_a and ok_b:
                    both_correct += 1
                elif ok_a:
                    a_only += 1
                elif ok_b:
                    b_only += 1
                else:
                    both_wrong += 1
            pairwise_agreement.append(
                {
                    "model_a": a,
                    "model_b": b,
                    "shared_samples": len(common),
                    "prediction_agreement_rate": exact_agreement / len(common),
                    "both_correct": both_correct,
                    f"{a}_only_correct": a_only,
                    f"{b}_only_correct": b_only,
                    "both_wrong": both_wrong,
                }
            )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runs": entries,
        "pairwise_agreement": pairwise_agreement,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Format a benchmark comparison report as a readable Markdown document."""
    lines = [
        "# RanjanaOCR Model Benchmark Comparison",
        "",
        f"Generated at: `{report['generated_at']}`",
        "",
        "## Aggregate Metrics",
        "",
    ]
    headers = ["Model", "Split"] + [title for _, title, _ in METRIC_COLUMNS]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for run in report["runs"]:
        row = [
            str(run.get("model", "")),
            str(run.get("split", "-")),
            *[_format_value(run.get(key), fmt) for key, _, fmt in METRIC_COLUMNS],
        ]
        lines.append("| " + " | ".join(row) + " |")

    if report["pairwise_agreement"]:
        lines.extend(["", "## Pairwise Prediction Agreement", ""])
        for pair in report["pairwise_agreement"]:
            lines.append(
                f"- **{pair['model_a']} vs {pair['model_b']}** "
                f"({pair['shared_samples']} shared samples): "
                f"agreement={pair['prediction_agreement_rate']:.4f}, "
                f"both_correct={pair['both_correct']}, "
                f"both_wrong={pair['both_wrong']}"
            )
    lines.append("")
    return "\n".join(lines)


def _parse_run_arg(spec: str, project_root: Path) -> tuple[str, Path]:
    if "=" in spec:
        name, raw_path = spec.split("=", 1)
    else:
        raw_path = spec
        name = Path(raw_path).parent.name or Path(raw_path).stem
    path = resolve_project_path(raw_path, raw_path, project_root)
    if path.is_dir():
        path = path / "metrics.json"
    return name.strip(), path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=get_project_root(Path(__file__)))
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Evaluation metrics.json or eval dir as name=path (repeatable, e.g. --run crnn=outputs/crnn/evaluations/test/metrics.json --run trocr=outputs/trocr/evaluations/test/metrics.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/benchmarks/latest"),
    )
    args = parser.parse_args()

    root = args.project_root.resolve()
    runs = [_parse_run_arg(spec, root) for spec in args.run]
    report = compare_runs(runs)
    markdown = render_markdown_report(report)

    out_dir = resolve_project_path(args.output_dir, "outputs/benchmarks/latest", root)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "comparison.json", report)
    (out_dir / "comparison.md").write_text(markdown, encoding="utf-8")

    print(markdown)
    print(f"Saved benchmark artifacts to {out_dir}")


if __name__ == "__main__":
    main()
