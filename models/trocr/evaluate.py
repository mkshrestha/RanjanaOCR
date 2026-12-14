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
import hashlib
import json
import random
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
from models.trocr.legacy_decode import legacy_decode  # noqa: E402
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
    parser.add_argument("--split", choices=("train", "validation", "test"))
    parser.add_argument("--start-line", type=int, default=0)
    parser.add_argument("--end-line", type=int, default=None)
    parser.add_argument("--unit-types", nargs="+", default=None, choices=["character", "word", "unknown"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--num-beams", type=int)
    parser.add_argument("--legacy-lag", action="store_true",
                        help="Diagnostic greedy decoding for double-shift checkpoints only")
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--deskew", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--binarize", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--clahe", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--top-confusions", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    root = args.project_root.resolve()
    local_checkpoint = resolve_project_path(args.checkpoint, "", root)
    run_path = local_checkpoint.parent / "run_config.json"
    run = json.loads(run_path.read_text(encoding="utf-8")) if local_checkpoint.is_dir() and run_path.is_file() else {}
    staged = run.get("stage") in {"characters", "words"}
    if staged and args.split_manifest is None:
        saved_split = local_checkpoint.parent / "split.csv"
        if hashlib.sha256(saved_split.read_bytes()).hexdigest() != run["manifest_sha256"]:
            raise ValueError(f"Saved split differs from the training manifest: {saved_split}")
        args.split_manifest = str(saved_split)
    args.split = args.split or ("validation" if staged else "test")
    args.unit_types = args.unit_types or (run["unit_types"] if staged else ["character"])
    args.num_beams = args.num_beams if args.num_beams is not None else (run.get("eval_num_beams", 1) if staged else 4)
    preprocessing = run.get("preprocessing", {}) if staged else {}
    for key, default in (("deskew", False), ("binarize", False), ("clahe", True)):
        if getattr(args, key) is None:
            setattr(args, key, preprocessing.get(key, default))
    args.checkpoint = str(local_checkpoint) if local_checkpoint.is_dir() else args.checkpoint
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor, model = load_trocr(args.checkpoint, device)
    model.eval()
    if args.legacy_lag and (args.num_beams != 1 or not args.output_dir or
                            getattr(model.config, "ranjana_loss_alignment", None)):
        parser.error("--legacy-lag needs an old checkpoint, --num-beams 1 and a separate --output-dir")
    if args.legacy_lag:
        destination = resolve_project_path(args.output_dir, "", root)
        if destination.exists() and any(destination.iterdir()):
            parser.error("Use a fresh --output-dir for legacy decoding")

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

    if args.sample_size is not None:
        if not 1 <= args.sample_size <= len(rows):
            parser.error("--sample-size must be between 1 and the selected split size")
        rows = random.Random(args.sample_seed).sample(rows, args.sample_size)
        print(f"Using {len(rows)} images with seed {args.sample_seed}")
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
    all_refs = [label for _, label in rows]
    inference_seconds: list[float] = []

    eval_start = time.perf_counter()
    with torch.no_grad():
        for batch_number, batch in enumerate(loader, 1):
            pixel_values = batch["pixel_values"].to(device)
            if device == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            if args.legacy_lag:
                features = model.get_encoder()(pixel_values, return_dict=True)
                generated_ids = legacy_decode(model, features, processor.tokenizer.bos_token_id,
                                              processor.tokenizer.eos_token_id, max_length)
            else:
                generated_ids = model.generate(pixel_values, max_length=max_length, num_beams=args.num_beams)
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - started) / len(pixel_values)

            preds = processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            all_preds.extend(preds)
            inference_seconds.extend([elapsed] * len(preds))
            if batch_number % 100 == 0 or batch_number == len(loader):
                eta = (time.perf_counter() - eval_start) * (len(rows) / len(all_preds) - 1)
                print(f"Evaluated {len(all_preds):,}/{len(rows):,} images | ETA {eta/60:.1f} min", flush=True)

    metrics = calculate_metrics(all_refs, all_preds, normalization="NFC", strip_edges=True)
    metrics.update(
        {
            "architecture": "trocr",
            "split": args.split if args.split_manifest else eval_tag,
            "num_beams": args.num_beams,
            "decoder": "legacy_lag" if args.legacy_lag else "generate",
            "sample_seed": args.sample_seed if args.sample_size else None,
            "rows_sha256": hashlib.sha256(json.dumps(rows, default=str).encode()).hexdigest(),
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
        print(f"  {count:4d}x  {ref!a:12s} -> {pred!a}")

    ckpt_name = Path(args.checkpoint).resolve().name
    default_out = (
        local_checkpoint.parent / "evaluation" if staged and eval_tag == "validation"
        else root / "outputs" / "trocr" / "evaluations" / f"{ckpt_name}_{eval_tag}"
    )
    if args.sample_size:
        default_out = default_out / f"sample_{args.sample_size}_seed{args.sample_seed}_beam{args.num_beams}"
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
