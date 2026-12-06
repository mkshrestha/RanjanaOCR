"""
train.py

Fine-tunes a TrOCR checkpoint on Ranjana OCR data, reading from the
centralized dataset directory (`datasets/annotations/labels.csv`, or an
optional shared split manifest `datasets/splits/shared_splits.csv`).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    default_data_collator,
)
from transformers.trainer_utils import get_last_checkpoint

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from evaluation.metrics import calculate_metrics, char_error_rate  # noqa: E402
from models.trocr.dataset import (  # noqa: E402
    LabelCSVDataset,
    filter_by_unit_type,
    load_label_rows,
    load_split_rows,
    stratified_holdout,
)
from models.trocr.model import configure_model_for_generation, load_trocr  # noqa: E402
from models.trocr.preprocessing import PreprocessConfig  # noqa: E402
from utils.config import load_json_config  # noqa: E402
from utils.paths import get_project_root, resolve_project_path  # noqa: E402
from utils.seed import set_seed  # noqa: E402

PROJECT_ROOT = get_project_root(Path(__file__))


def build_compute_metrics(processor):
    def compute_metrics(eval_pred):
        pred_ids = eval_pred.predictions
        label_ids = eval_pred.label_ids

        label_ids = np.where(label_ids != -100, label_ids, processor.tokenizer.pad_token_id)
        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        summary = calculate_metrics(label_str, pred_str, normalization="NFC", strip_edges=True)
        return {
            "cer": float(summary["cer"]),
            "wer": float(summary["wer"]),
            "exact_match": float(summary["exact_match_accuracy"]),
        }

    return compute_metrics


class JsonlLoggingCallback(TrainerCallback):
    """Appends Trainer log events to output_dir/training_log.jsonl."""

    def __init__(self, log_path: Path):
        self.log_path = log_path

    def _append(self, entry: dict) -> None:
        entry["timestamp"] = datetime.now(timezone.utc).isoformat()
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        entry = {
            "event": "eval" if any(k.startswith("eval_") for k in logs) else "train_step",
            "epoch": state.epoch,
            "global_step": state.global_step,
            **logs,
        }
        self._append(entry)

    def on_train_begin(self, args, state, control, **kwargs):
        self._append({"event": "train_begin"})

    def on_train_end(self, args, state, control, **kwargs):
        self._append({"event": "train_end", "final_global_step": state.global_step})


def write_run_config(output_dir: Path, args, train_rows, val_rows, device: str) -> None:
    """Write a static snapshot of dataset selection, hyperparameters, and hardware."""
    info = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": args.config,
        "pretrained": args.pretrained,
        "labels_csv": args.labels_csv,
        "split_manifest": args.split_manifest,
        "start_line": args.start_line,
        "end_line": args.end_line,
        "unit_types": args.unit_types,
        "dataset_size_selected": len(train_rows) + len(val_rows),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "holdout_per_class": args.holdout_per_class,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "gradient_checkpointing": args.gradient_checkpointing,
        "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
        "optimizer": args.optim,
        "learning_rate": args.lr,
        "max_target_length": args.max_target_length,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "fp16": args.fp16,
        "eval_num_beams": args.eval_num_beams,
        "dataloader_num_workers": args.dataloader_num_workers,
        "dataloader_persistent_workers": args.dataloader_persistent_workers,
        "seed": args.seed,
        "preprocessing": {"deskew": args.deskew, "binarize": args.binarize, "clahe": args.clahe},
        "device": device,
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_total_memory_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            if torch.cuda.is_available()
            else None
        ),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "output_dir": str(output_dir),
    }
    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(f"Wrote run config to {output_dir / 'run_config.json'}")


def parse_args() -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    pre_parser.add_argument("--config", default="configs/trocr.json")
    pre_args, _ = pre_parser.parse_known_args()

    resolved_root = pre_args.project_root.resolve()
    cfg_path = resolve_project_path(pre_args.config, "configs/trocr.json", resolved_root)
    cfg = load_json_config(cfg_path) if cfg_path.is_file() else {}
    prep = cfg.get("preprocessing", {})

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, default=resolved_root)
    parser.add_argument("--config", default=str(cfg_path))
    parser.add_argument(
        "--pretrained",
        default=cfg.get("pretrained", "microsoft/trocr-base-printed"),
        help="HF hub checkpoint, or a local path to a previous stage's --output-dir.",
    )
    parser.add_argument("--labels-csv", default=None)
    parser.add_argument(
        "--split-manifest",
        default=cfg.get("split_manifest", None),
        help="Optional shared_splits.csv manifest; when provided, overrides --start-line/--end-line/--holdout-per-class.",
    )
    parser.add_argument("--start-line", type=int, default=cfg.get("start_line", 0))
    parser.add_argument("--end-line", type=int, default=cfg.get("end_line", None))
    parser.add_argument(
        "--unit-types",
        nargs="+",
        default=cfg.get("unit_types", ["character"]),
        choices=["character", "word", "unknown"],
    )
    parser.add_argument("--holdout-per-class", type=int, default=cfg.get("holdout_per_class", 1))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=int, default=cfg.get("epochs", 15))
    parser.add_argument("--batch-size", type=int, default=cfg.get("batch_size", 32))
    parser.add_argument("--eval-batch-size", type=int, default=cfg.get("eval_batch_size", 32))
    parser.add_argument(
        "--gradient-accumulation-steps", type=int, default=cfg.get("gradient_accumulation_steps", 1)
    )
    parser.add_argument(
        "--gradient-checkpointing", action="store_true", default=bool(cfg.get("gradient_checkpointing", False))
    )
    parser.add_argument(
        "--optim",
        default=cfg.get("optim", "adamw_torch"),
        choices=["adamw_torch", "adafactor", "adamw_bnb_8bit"],
    )
    parser.add_argument("--lr", type=float, default=cfg.get("learning_rate", 5e-5))
    parser.add_argument("--max-target-length", type=int, default=cfg.get("max_target_length", 24))
    parser.add_argument("--warmup-ratio", type=float, default=cfg.get("warmup_ratio", 0.1))
    parser.add_argument("--weight-decay", type=float, default=cfg.get("weight_decay", 0.01))
    parser.add_argument("--seed", type=int, default=cfg.get("seed", 42))
    parser.add_argument("--fp16", action="store_true", default=torch.cuda.is_available())
    parser.add_argument("--no-fp16", dest="fp16", action="store_false")
    parser.add_argument("--deskew", action="store_true", default=bool(prep.get("deskew", False)))
    parser.add_argument("--binarize", action="store_true", default=bool(prep.get("binarize", False)))
    parser.add_argument("--no-clahe", dest="clahe", action="store_false", default=bool(prep.get("clahe", True)))
    parser.add_argument("--eval-num-beams", type=int, default=cfg.get("eval_num_beams", 1))
    parser.add_argument("--dataloader-num-workers", type=int, default=cfg.get("dataloader_num_workers", 2))
    parser.add_argument(
        "--dataloader-persistent-workers",
        action="store_true",
        default=bool(cfg.get("dataloader_persistent_workers", True)),
    )
    parser.add_argument("--resume-from-checkpoint", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    cfg_path = resolve_project_path(args.config, "configs/trocr.json", root)
    cfg = load_json_config(cfg_path) if cfg_path.is_file() else {}

    args.labels_csv = str(
        resolve_project_path(args.labels_csv, cfg.get("labels_csv", "datasets/annotations/labels.csv"), root)
    )
    output_dir = resolve_project_path(
        args.output_dir, cfg.get("output_dir", "outputs/trocr/checkpoints/default"), root
    )

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(f"Device: {device} | fp16: {args.fp16}")
    if device == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(0)} "
            f"({torch.cuda.get_device_properties(0).total_memory / (1024 ** 3):.1f} GB)"
        )

    print(f"Loading processor + model from: {args.pretrained}")
    processor, model = load_trocr(args.pretrained, device)
    configure_model_for_generation(model, processor, args.max_target_length)

    preprocess_cfg = PreprocessConfig(do_deskew=args.deskew, do_binarize=args.binarize, do_clahe=args.clahe)
    print(f"Preprocessing: deskew={args.deskew} binarize={args.binarize} clahe={args.clahe}")

    if args.split_manifest:
        manifest_path = resolve_project_path(args.split_manifest, "datasets/splits/shared_splits.csv", root)
        train_rows = filter_by_unit_type(load_split_rows(manifest_path, "train"), tuple(args.unit_types))
        val_rows = filter_by_unit_type(load_split_rows(manifest_path, "validation"), tuple(args.unit_types))
        print(f"Loaded shared split manifest: {manifest_path}")
    else:
        rows = load_label_rows(Path(args.labels_csv), start_line=args.start_line, end_line=args.end_line)
        rows = filter_by_unit_type(rows, tuple(args.unit_types))
        print(
            f"Selected {len(rows)} rows from {args.labels_csv} "
            f"[lines {args.start_line}:{args.end_line or 'end'}], unit_types={args.unit_types}"
        )
        train_rows, val_rows = stratified_holdout(rows, holdout_per_class=args.holdout_per_class, seed=args.seed)

    print(
        f"Train: {len(train_rows)} rows | Validation: {len(val_rows)} rows "
        f"(holdout_per_class={args.holdout_per_class})"
    )
    print(
        f"Batch size: {args.batch_size} | Gradient accumulation: {args.gradient_accumulation_steps} "
        f"| Effective batch size: {args.batch_size * args.gradient_accumulation_steps}"
    )
    print(f"Optimizer: {args.optim} | LR: {args.lr} | Epochs: {args.epochs}")

    common_kwargs = dict(
        project_root=root,
        processor=processor,
        preprocess_cfg=preprocess_cfg,
        max_target_length=args.max_target_length,
    )
    train_dataset = LabelCSVDataset(samples=train_rows, **common_kwargs)
    eval_dataset = LabelCSVDataset(samples=val_rows, **common_kwargs)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_run_config(output_dir, args, train_rows, val_rows, device)
    log_path = output_dir / "training_log.jsonl"
    print(f"Detailed per-step/per-eval log: {log_path}")

    resume_checkpoint = None
    if args.resume_from_checkpoint == "auto":
        resume_checkpoint = get_last_checkpoint(str(output_dir))
        if resume_checkpoint is None:
            print(f"--resume-from-checkpoint auto: no checkpoint found in {output_dir}, starting fresh.")
        else:
            print(f"--resume-from-checkpoint auto: resuming from {resume_checkpoint}")
    elif args.resume_from_checkpoint:
        resume_checkpoint = args.resume_from_checkpoint
        if not Path(resume_checkpoint).is_dir():
            raise ValueError(f"--resume-from-checkpoint path does not exist: {resume_checkpoint}")
        print(f"Resuming from explicit checkpoint: {resume_checkpoint}")

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=args.gradient_checkpointing,
        optim=args.optim,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        fp16=args.fp16,
        predict_with_generate=True,
        generation_max_length=args.max_target_length,
        generation_num_beams=args.eval_num_beams,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=25,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        report_to=["none"],
        seed=args.seed,
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_persistent_workers=(args.dataloader_persistent_workers and args.dataloader_num_workers > 0),
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=processor.tokenizer,
        data_collator=default_data_collator,
        compute_metrics=build_compute_metrics(processor),
        callbacks=[JsonlLoggingCallback(log_path)],
    )

    trainer.train(resume_from_checkpoint=resume_checkpoint)

    print("Saving final model + processor...")
    trainer.save_model(str(output_dir / "final"))
    processor.save_pretrained(str(output_dir / "final"))

    metrics = trainer.evaluate(eval_dataset)
    print("Final validation metrics:", metrics)
    with open(output_dir / "final_eval_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
