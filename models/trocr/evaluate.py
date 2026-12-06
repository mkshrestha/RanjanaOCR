"""
evaluate.py

Evaluate a fine-tuned TrOCR checkpoint over a slice of labels.csv or a
shared split manifest, computing unified CER/WER metrics, top confusion
pairs, and saving standardized benchmark artifacts (metrics.json,
predictions.csv, character_confusions.json).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from evaluation.metrics import calculate_metrics, character_error_counts, edit_distance  # noqa: E402
from models.trocr.dataset import (  # noqa: E402
    LabelCSVDataset,
    filter_by_unit_type,
    load_label_rows,
    load_split_rows,
)
from models.trocr.model import load_trocr  # noqa: E402
from models.trocr.preprocessing import PreprocessConfig  # noqa: E402
from utils.paths import get_project_root, resolve_project_path  # noqa: E402
from utils.text import normalize_text  # noqa: E402

PROJECT_ROOT = get_project_root(Path(__file__))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--labels-csv", default=None)
    parser.add_argument("--split-manifest", default=None)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--start-line", type=int, default=0)
    parser.add_argument("--end-line", type=int, default=None)
    parser.add_argument("--unit-types", nargs="+", default=["character"], choices=["character", "word", "unknown"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--deskew", action="store_true", default=False)
    parser.add_argument("--binarize", action="store_true", default=False)
    parser.add_argument("--no-clahe", dest="clahe", action="store_false", default=True)
    parser.add_argument("--top-confusions", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    root = args.project_root.resolve()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor, model = load_trocr(args.checkpoint, device)
    model.eval()

    max_length = args.max_length or getattr(model.generation_config, "max_length", None) or 24

    if args.split_manifest:
        manifest_path = resolve_project_path(args.split_manifest, "datasets/splits/shared_splits.csv", root)
        rows = load_split_rows(manifest_path, args.split)
        rows = filter_by_unit_type(rows, tuple(args.unit_types))
        eval_tag = args.split
        print(f"Evaluating on {len(rows)} rows from {manifest_path} [split={args.split}], unit_types={args.unit_types}")
    else:
        labels_csv = resolve_project_path(args.labels_csv, "datasets/annotations/labels.csv", root)
        rows = load_label_rows(labels_csv, start_line=args.start_line, end_line=args.end_line)
        rows = filter_by_unit_type(rows, tuple(args.unit_types))
        eval_tag = f"lines_{args.start_line}_{args.end_line or 'end'}"
        print(
            f"Evaluating on {len(rows)} rows from {labels_csv} "
            f"[lines {args.start_line}:{args.end_line or 'end'}], unit_types={args.unit_types}"
        )

    preprocess_cfg = PreprocessConfig(do_deskew=args.deskew, do_binarize=args.binarize, do_clahe=args.clahe)
    dataset = LabelCSVDataset(
        samples=rows,
        project_root=root,
        processor=processor,
        preprocess_cfg=preprocess_cfg,
        max_target_length=max_length,
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    all_preds: list[str] = []
    all_refs: list[str] = []
    inference_seconds: list[float] = []

    with torch.no_grad():
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device)
            if device == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            generated_ids = model.generate(pixel_values, max_length=max_length, num_beams=args.num_beams)
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - started) / len(pixel_values)

            preds = processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            labels = batch["labels"].clone()
            labels[labels == -100] = processor.tokenizer.pad_token_id
            refs = processor.tokenizer.batch_decode(labels, skip_special_tokens=True)

            all_preds.extend(preds)
            all_refs.extend(refs)
            inference_seconds.extend([elapsed] * len(preds))

    metrics = calculate_metrics(all_refs, all_preds, normalization="NFC", strip_edges=True)
    metrics.update(
        {
            "architecture": "trocr",
            "split": args.split if args.split_manifest else eval_tag,
            "num_beams": args.num_beams,
            "max_length": max_length,
            "mean_inference_seconds_per_sample": sum(inference_seconds) / len(inference_seconds),
            "device": device,
            "checkpoint": str(args.checkpoint),
        }
    )

    print(f"\nOverall Macro CER: {metrics['cer']:.4f} | Micro CER: {metrics['micro_cer']:.4f}")
    print(f"Overall Macro WER: {metrics['wer']:.4f} | Micro WER: {metrics['micro_wer']:.4f}")
    print(
        f"Exact-match accuracy: {metrics['exact_match_accuracy']:.4f} "
        f"({metrics['exact_matches']}/{metrics['samples']})"
    )

    confusions = character_error_counts(all_refs, all_preds, normalization="NFC", strip_edges=True)
    print(f"\nTop {args.top_confusions} confusion pairs (actual -> predicted):")
    for (ref, pred), count in confusions.most_common(args.top_confusions):
        print(f"  {count:4d}x  {ref!r:12s} -> {pred!r}")

    ckpt_name = Path(args.checkpoint).resolve().name
    default_out = root / "outputs" / "trocr" / "evaluations" / f"{ckpt_name}_{eval_tag}"
    out_dir = resolve_project_path(args.output_dir, default_out, root)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    pred_rows = []
    for (image_path, _), ref, pred, secs in zip(rows, all_refs, all_preds, inference_seconds):
        ref_norm = normalize_text(ref, "NFC", True)
        pred_norm = normalize_text(pred, "NFC", True)
        pred_rows.append(
            {
                "image_path": image_path,
                "reference": ref_norm,
                "prediction": pred_norm,
                "exact_match": ref_norm == pred_norm,
                "cer": edit_distance(list(ref_norm), list(pred_norm)) / max(1, len(ref_norm)),
                "wer": edit_distance(ref_norm.split(), pred_norm.split()) / max(1, len(ref_norm.split())),
                "inference_seconds": secs,
            }
        )
    with (out_dir / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_path", "reference", "prediction", "exact_match", "cer", "wer", "inference_seconds"],
        )
        writer.writeheader()
        writer.writerows(pred_rows)

    confusion_rows = [
        {"actual": pair[0], "predicted": pair[1], "count": count}
        for pair, count in confusions.most_common()
    ]
    (out_dir / "character_confusions.json").write_text(
        json.dumps(confusion_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nSaved evaluation artifacts to {out_dir}")


if __name__ == "__main__":
    main()
