"""Evaluate a saved CRNN checkpoint on a declared validation or test split."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from evaluation.metrics import calculate_metrics, character_error_counts, edit_distance  # noqa: E402
from models.crnn.data import OCRDataset, collate_batch, load_samples, load_split_manifest  # noqa: E402
from models.crnn.decoding import beam_decode, greedy_decode  # noqa: E402
from models.crnn.runtime import load_checkpoint  # noqa: E402
from utils.paths import get_project_root, resolve_image_path, resolve_project_path  # noqa: E402
from utils.text import normalize_text  # noqa: E402

PROJECT_ROOT = get_project_root(Path(__file__))


def _write_predictions(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["sample_id", "image_path", "reference", "prediction", "exact_match", "cer", "wer", "inference_seconds"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _save_visualization(path: Path, rows: list[dict[str, Any]], root: Path, count: int = 16) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    selected = rows[:count]
    if not selected:
        return
    columns = 2
    figure, axes = plt.subplots(len(selected), columns, figsize=(12, max(3, len(selected) * 2.2)), squeeze=False)
    for row_index, row in enumerate(selected):
        img_path = resolve_image_path(row["image_path"], root)
        with Image.open(img_path) as image:
            axes[row_index, 0].imshow(image.convert("L"), cmap="gray")
        axes[row_index, 0].axis("off")
        axes[row_index, 0].set_title(row["image_path"], fontsize=7)
        color = "darkgreen" if row["exact_match"] else "darkred"
        axes[row_index, 1].text(0.01, 0.72, f"GT: {row['reference']}", fontsize=10, wrap=True)
        axes[row_index, 1].text(0.01, 0.32, f"PR: {row['prediction']}", fontsize=10, color=color, wrap=True)
        axes[row_index, 1].axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--labels-csv", type=Path, default=None)
    parser.add_argument("--metadata-csv", type=Path, default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--decode", choices=("greedy", "beam"), default="greedy")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    root = args.project_root.resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    labels_csv = resolve_project_path(args.labels_csv, config.get("labels_csv", "datasets/annotations/labels.csv"), root)
    metadata_csv = resolve_project_path(args.metadata_csv, config.get("metadata_csv", "datasets/metadata/metadata.csv"), root)
    manifest_path = resolve_project_path(args.split_manifest, config.get("split_manifest", "datasets/splits/shared_splits.csv"), root)

    samples = load_samples(labels_csv, metadata_csv, config["unicode_normalization"], config["strip_edge_whitespace"])
    stage = config.get("stage", "mixed")
    if stage in {"characters", "words"}:
        prefix = "unit:C" if stage == "characters" else "unit:W"
        samples = [sample for sample in samples if sample.group_key.startswith(prefix)]
    assignments = load_split_manifest(
        manifest_path, samples, config["unicode_normalization"], config["strip_edge_whitespace"],
        character_holdout=stage == "characters",
    )
    selected = [sample for sample in samples if assignments[sample.image_path] == args.split]
    if not selected:
        raise ValueError(f"No samples assigned to split={args.split!r}")

    dataset = OCRDataset(
        selected,
        root,
        checkpoint["vocabulary"],
        int(config["image_height"]),
        int(config["max_width"]),
        bool(config["clahe"]),
        float(config["clahe_clip_limit"]),
        tuple(config["clahe_grid_size"]),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch,
        pin_memory=device.type == "cuda",
    )
    references: list[str] = []
    predictions: list[str] = []
    sample_ids: list[str] = []
    image_paths: list[str] = []
    inference_seconds: list[float] = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            images = batch["images"].to(device, non_blocking=True)
            widths = batch["widths"]
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            logits = model(images)
            output_lengths = model.output_lengths(widths)
            if args.decode == "beam":
                batch_predictions = beam_decode(logits, checkpoint["vocabulary"], output_lengths, args.beam_width)
            else:
                batch_predictions = greedy_decode(logits, checkpoint["vocabulary"], output_lengths)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - started) / len(batch_predictions)
            references.extend(batch["labels"])
            predictions.extend(batch_predictions)
            sample_ids.extend(batch["sample_ids"])
            image_paths.extend(batch["image_paths"])
            inference_seconds.extend([elapsed] * len(batch_predictions))

    normalization = config["unicode_normalization"]
    strip_edges = config["strip_edge_whitespace"]
    metrics = calculate_metrics(references, predictions, normalization, strip_edges)
    metrics.update(
        {
            "architecture": "crnn",
            "split": args.split,
            "decoder": args.decode,
            "beam_width": args.beam_width if args.decode == "beam" else None,
            "mean_inference_seconds_per_sample": sum(inference_seconds) / len(inference_seconds),
            "device": str(device),
            "checkpoint": str(args.checkpoint),
        }
    )
    rows = []
    for sid, image_path, ref, pred, seconds in zip(sample_ids, image_paths, references, predictions, inference_seconds):
        ref_norm = normalize_text(ref, normalization, strip_edges)
        pred_norm = normalize_text(pred, normalization, strip_edges)
        rows.append(
            {
                "sample_id": sid,
                "image_path": image_path,
                "reference": ref_norm,
                "prediction": pred_norm,
                "exact_match": ref_norm == pred_norm,
                "cer": edit_distance(list(ref_norm), list(pred_norm)) / max(1, len(ref_norm)),
                "wer": edit_distance(ref_norm.split(), pred_norm.split()) / max(1, len(ref_norm.split())),
                "inference_seconds": seconds,
            }
        )
    default_eval_dir = root / "outputs" / "crnn" / "evaluations" / f"{args.checkpoint.resolve().parent.name}_{args.split}"
    report_dir = resolve_project_path(args.output_dir, default_eval_dir, root)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_predictions(report_dir / "predictions.csv", rows)
    confusions = character_error_counts(references, predictions, normalization, strip_edges)
    confusion_rows = [
        {"actual": pair[0], "predicted": pair[1], "count": count} for pair, count in confusions.most_common()
    ]
    (report_dir / "character_confusions.json").write_text(
        json.dumps(confusion_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _save_visualization(report_dir / "prediction_samples.png", rows, root)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Saved predictions, metrics, confusion analysis, and visualization to {report_dir}")


if __name__ == "__main__":
    main()
