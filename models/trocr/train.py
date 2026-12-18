"""
train.py

Fine-tunes a TrOCR checkpoint on Ranjana OCR data, reading from the
centralized dataset directory (`datasets/annotations/labels.csv`, or an
optional shared split manifest `datasets/splits/shared_splits.csv`).
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
import hashlib
import json
import platform
import random
import shutil
import sys
import time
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

from evaluation.metrics import calculate_metrics  # noqa: E402
from models.trocr.dataset import (  # noqa: E402
    LabelCSVDataset,
    collate_dynamic_targets,
    filter_by_unit_type,
    load_label_rows,
    load_split_rows,
    stratified_holdout,
)
from models.trocr.model import (  # noqa: E402
    LOSS_ALIGNMENT,
    configure_training_loss,
    configure_model_for_generation,
    extend_iast_vocabulary,
    load_trocr,
    validate_decoder_vocabulary,
)
from models.trocr.preprocessing import PreprocessConfig  # noqa: E402
from utils.config import load_json_config  # noqa: E402
from utils.paths import get_project_root, resolve_project_path  # noqa: E402
from utils.text import normalize_text  # noqa: E402
from utils.seed import set_seed  # noqa: E402

PROJECT_ROOT = get_project_root(Path(__file__))


def build_compute_metrics(processor, pilot_rows=None, pilot_output=None):
    def compute_metrics(eval_pred):
        pred_ids = eval_pred.predictions
        label_ids = eval_pred.label_ids

        label_ids = np.where(label_ids >= 0, label_ids, processor.tokenizer.pad_token_id)
        pred_ids = np.where(pred_ids >= 0, pred_ids, processor.tokenizer.pad_token_id)
        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

        if pilot_output is not None:
            if len(pilot_rows) != len(pred_str) or len(label_str) != len(pred_str):
                raise ValueError("Pilot prediction count differs from validation panel")
            with pilot_output.open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.writer(stream)
                writer.writerow(["image_path", "reference", "prediction"])
                for (path, ref), decoded, pred in zip(pilot_rows, label_str, pred_str):
                    if normalize_text(decoded, "NFC", True) != ref:
                        raise ValueError(f"Unexpected pilot validation reference for {path}")
                    writer.writerow([path, ref, pred])

        summary = calculate_metrics(label_str, pred_str, normalization="NFC", strip_edges=True)
        return {
            "cer": float(summary["cer"]),
            "wer": float(summary["wer"]),
            "exact_match": float(summary["exact_match_accuracy"]),
        }

    return compute_metrics


class JsonlLoggingCallback(TrainerCallback):
    """Appends Trainer log events to output_dir/training_log.jsonl."""

    def __init__(self, log_path: Path, recovery_steps=0):
        self.log_path = log_path
        self.recovery_steps = recovery_steps

    def on_step_end(self, args, state, control, **kwargs):
        # Let the normal epoch-end evaluation save the boundary checkpoint.
        if (self.recovery_steps and state.global_step % self.recovery_steps == 0
                and state.global_step < state.max_steps and state.epoch % 1):
            control.should_save = True
        return control

    def on_save(self, args, state, control, **kwargs):
        self._append({"event": "checkpoint", "global_step": state.global_step})
        print(f"Saved checkpoint-{state.global_step}", flush=True)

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
        if "loss" in logs and state.global_step > self.start_step:
            elapsed = time.monotonic() - self.started
            remaining = state.max_steps - state.global_step
            eta = elapsed * remaining / (state.global_step - self.start_step)
            entry.update(total_steps=state.max_steps, estimated_seconds_remaining=round(eta))
            print(f"Step {state.global_step:,}/{state.max_steps:,} | approximate ETA {eta/3600:.2f} h", flush=True)
        self._append(entry)

    def on_train_begin(self, args, state, control, **kwargs):
        self.started = time.monotonic()
        self.start_step = state.global_step
        self._append({"event": "train_begin", "global_step": state.global_step})

    def on_train_end(self, args, state, control, **kwargs):
        self._append({"event": "train_end", "final_global_step": state.global_step})


def write_run_config(output_dir: Path, args, train_rows, val_rows, device: str) -> None:
    """Write a static snapshot of dataset selection, hyperparameters, and hardware."""
    info = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": args.config,
        "pretrained": str(args.pretrained),
        "stage": args.stage,
        "dataset": args.dataset,
        "extend_iast_vocab": args.extend_iast_vocab,
        "added_iast_tokens": args.added_iast_tokens,
        "iast_token_ids": args.iast_token_ids,
        "min_token_count": args.min_token_count,
        "manifest_sha256": args.manifest_sha256,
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
        "loss_alignment": LOSS_ALIGNMENT,
        "learning_rate": args.lr,
        "max_target_length": args.max_target_length,
        "dynamic_padding": args.dynamic_padding,
        "benchmark_steps": args.benchmark_steps,
        "recovery_steps": args.recovery_steps,
        "benchmark_eval_samples": args.benchmark_eval_samples,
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
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(f"Wrote run config to {output_dir / 'run_config.json'}")


def parse_args() -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    pre_parser.add_argument("--config", default="configs/trocr.json")
    pre_parser.add_argument("--stage", choices=("characters", "words"))
    pre_args, _ = pre_parser.parse_known_args()

    resolved_root = pre_args.project_root.resolve()
    cfg_path = resolve_project_path(pre_args.config, "configs/trocr.json", resolved_root)
    if not cfg_path.is_file() and pre_args.config != "configs/trocr.json":
        pre_parser.error(f"Missing configuration: {cfg_path}")
    cfg = load_json_config(cfg_path) if cfg_path.is_file() else {}
    if "stage_defaults" in cfg and pre_args.stage not in cfg["stage_defaults"]:
        pre_parser.error("Choose a --stage supported by this configuration")
    prep = cfg.get("preprocessing", {})

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, default=resolved_root)
    parser.add_argument("--config", default=str(cfg_path))
    parser.add_argument(
        "--pretrained",
        default=cfg.get("pretrained", "microsoft/trocr-base-printed"),
        help="Initial Hugging Face model ID or local export directory.",
    )
    parser.add_argument("--labels-csv", default=None)
    parser.add_argument("--metadata-csv", type=Path)
    parser.add_argument("--stage", choices=("characters", "words"), help="Match a completed CRNN stage's image split")
    parser.add_argument("--init-from", type=Path, help="Best TrOCR character export used to initialize word training")
    parser.add_argument(
        "--extend-iast-vocab",
        action=argparse.BooleanOptionalAction, default=False,
        help="Extend the IAST tokenizer when initializing either matched stage",
    )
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
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument(
        "--gradient-accumulation-steps", type=int, default=None
    )
    parser.add_argument(
        "--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=bool(cfg.get("gradient_checkpointing", False))
    )
    parser.add_argument(
        "--optim",
        default=cfg.get("optim", "adamw_torch"),
        choices=["adamw_torch", "adafactor", "adamw_bnb_8bit"],
    )
    parser.add_argument("--lr", type=float, default=cfg.get("learning_rate", 5e-5))
    parser.add_argument("--max-target-length", type=int, default=None)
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
    parser.add_argument("--min-token-count", type=int, default=20, help="Minimum training-label occurrences for discovered IAST tokens")
    parser.add_argument("--dynamic-padding", action=argparse.BooleanOptionalAction, default=False,
                        help="Pad labels to the longest target in each batch")
    parser.add_argument("--recovery-steps", type=int, default=None,
                        help="Extra resumable saves every N optimizer steps (words: 1000, 0 disables)")
    parser.add_argument("--benchmark-steps", type=int, help="Short run without checkpoint saves")
    parser.add_argument("--benchmark-eval-samples", type=int, default=0,
                        help="Evaluate a seeded validation subset after the benchmark")
    parser.add_argument("--resume-from-checkpoint", default=None)
    defaults = cfg.get("stage_defaults", {}).get(pre_args.stage, {})
    allowed = {"epochs", "batch_size", "eval_batch_size", "gradient_accumulation_steps",
               "max_target_length", "extend_iast_vocab", "dynamic_padding", "output_dir"}
    if defaults.keys() - allowed:
        parser.error(f"Unknown stage settings: {sorted(defaults.keys() - allowed)}")
    parser.set_defaults(**defaults)
    parser.add_argument("--dataset", choices=("rendered", "photographed"), default="rendered")
    args = parser.parse_args()
    if args.dataset == "photographed":
        if args.stage != "characters" or args.labels_csv or args.metadata_csv or args.split_manifest:
            parser.error("Photographed training requires --stage characters and the independent capture manifests")
        if not args.benchmark_steps and (not args.output_dir or args.output_dir == defaults.get("output_dir")):
            args.output_dir = "outputs/photographed/trocr/stage1_characters"
        args.holdout_per_class = 0
    if args.benchmark_steps and defaults and args.output_dir == defaults.get("output_dir"):
        parser.error("Use a separate --output-dir for the benchmark")
    if args.recovery_steps is None:
        args.recovery_steps = 1000 if args.stage == "words" else 0
    if args.recovery_steps < 0:
        parser.error("--recovery-steps must be nonnegative")
    if args.benchmark_steps:
        args.recovery_steps = 0
    if args.benchmark_eval_samples < 0 or (args.benchmark_eval_samples and not args.benchmark_steps):
        parser.error("--benchmark-eval-samples requires --benchmark-steps and a nonnegative size")
    if args.benchmark_steps is not None and (
        args.benchmark_steps < 1 or not args.stage or not args.output_dir or args.resume_from_checkpoint
    ):
        parser.error("--benchmark-steps requires a positive count, --stage, a fresh --output-dir, and no resume")
    if args.init_from and args.stage != "words":
        parser.error("--init-from requires --stage words")
    if args.extend_iast_vocab and not args.stage:
        parser.error("--extend-iast-vocab requires --stage characters or --stage words")
    if args.min_token_count < 1:
        parser.error("--min-token-count must be positive")
    args.epochs = args.epochs if args.epochs is not None else (50 if args.stage else cfg.get("epochs", 15))
    args.batch_size = args.batch_size if args.batch_size is not None else (4 if args.stage else cfg.get("batch_size", 32))
    args.eval_batch_size = args.eval_batch_size if args.eval_batch_size is not None else (4 if args.stage else cfg.get("eval_batch_size", 32))
    args.gradient_accumulation_steps = (args.gradient_accumulation_steps if args.gradient_accumulation_steps is not None
                                        else (4 if args.stage else cfg.get("gradient_accumulation_steps", 1)))
    args.max_target_length = args.max_target_length if args.max_target_length is not None else (64 if args.stage else cfg.get("max_target_length", 24))
    if min(args.epochs, args.batch_size, args.eval_batch_size, args.gradient_accumulation_steps, args.max_target_length) < 1:
        parser.error("Epochs, batch sizes, accumulation, and target length must be positive")
    return args


def load_comparison_rows(args, root, manifest_path):
    from models.crnn.data import load_samples, load_split_manifest

    metadata = resolve_project_path(args.metadata_csv, "datasets/metadata/metadata.csv", root)
    if not metadata.is_file():
        raise FileNotFoundError(f"Render metadata is required to audit the split: {metadata}")
    corpus = load_samples(Path(args.labels_csv), metadata)
    prefix = "unit:C" if args.stage == "characters" else "unit:W"
    samples = [sample for sample in corpus if sample.group_key.startswith(prefix)]
    assignments = load_split_manifest(manifest_path, samples, character_holdout=args.stage == "characters")
    rows = {"train": [], "validation": []}
    for sample in samples:
        split = assignments[sample.image_path]
        if split not in rows:
            raise ValueError("A matched stage requires a train/validation manifest")
        rows[split].append((sample.image_path, sample.label))
    if getattr(args, "dataset", "rendered") == "photographed":
        return rows["train"], rows["validation"]
    if args.stage == "characters":
        counts = Counter(sample.label for sample in samples)
        validation = Counter(label for _, label in rows["validation"])
        if validation != Counter({label: 1 for label, n in counts.items() if n > 1}):
            raise ValueError("Character manifest must hold out one image per label with multiple samples")
    else:
        char_sources = {s.source_text for s in corpus if s.group_key.startswith("unit:C") and s.source_text}
        if any(s.source_text in char_sources and assignments[s.image_path] != "train" for s in samples):
            raise ValueError("A word in validation also occurred in the character corpus")
        groups = {sample.group_key: assignments[sample.image_path] for sample in samples}
        expected_train = min(max(round(len(groups) * 0.9), 1), len(groups) - 1)
        if list(groups.values()).count("train") != expected_train:
            raise ValueError("Word manifest must contain a 90/10 split of word groups")
    return rows["train"], rows["validation"]


def validate_targets(tokenizer, rows, max_length):
    labels = sorted({label for _, label in rows})
    for start in range(0, len(labels), 256):
        references = labels[start:start + 256]
        ids = tokenizer(references, truncation=False, verbose=False).input_ids
        for label, tokens in zip(references, ids):
            if len(tokens) > max_length:
                raise ValueError(f"Target {label!r} needs {len(tokens)} tokens; increase --max-target-length")
        decoded = tokenizer.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for reference, actual in zip(references, decoded):
            if normalize_text(actual, "NFC", True) != reference:
                raise ValueError(f"Tokenizer cannot round-trip label {reference!r}: decoded {actual!r}")


def resolve_resume(args, output_dir, root):
    if args.resume_from_checkpoint == "auto":
        checkpoint = get_last_checkpoint(str(output_dir)) if output_dir.is_dir() else None
        return Path(checkpoint) if checkpoint else None
    if args.resume_from_checkpoint:
        path = resolve_project_path(args.resume_from_checkpoint, "", root)
        if not path.is_dir():
            raise FileNotFoundError(f"TrOCR resume checkpoint does not exist: {path}")
        return path
    return None


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    cfg_path = resolve_project_path(args.config, "configs/trocr.json", root)
    cfg = load_json_config(cfg_path) if cfg_path.is_file() else {}

    args.labels_csv = str(
        resolve_project_path(args.labels_csv, cfg.get("labels_csv", "datasets/annotations/labels.csv"), root)
    )
    stage_name = {"characters": "stage1_characters", "words": "stage2_words"}.get(args.stage)
    default_output = f"outputs/trocr/{stage_name}" if stage_name else cfg.get("output_dir", "outputs/trocr/checkpoints/default")
    output_dir = resolve_project_path(args.output_dir, default_output, root)
    resume_checkpoint = resolve_resume(args, output_dir, root)
    if resume_checkpoint:
        saved = load_json_config(resume_checkpoint / "config.json")
        if saved.get("ranjana_loss_alignment") != LOSS_ALIGNMENT:
            raise ValueError("Unverified loss alignment. Start a fresh run in a new directory.")
    args.manifest_sha256 = None
    args.added_iast_tokens = []
    args.iast_token_ids = {}
    if stage_name:
        if args.dataset == "photographed":
            from models.photo_data import manifest
            manifest_path = manifest(root)
            args.labels_csv = str(manifest_path)
            args.metadata_csv = manifest_path
        else:
            manifest_path = resolve_project_path(args.split_manifest, f"outputs/crnn/{stage_name}/split.csv", root)
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Copy the CRNN {args.stage} split.csv to {manifest_path} or set --split-manifest")
        if output_dir.is_dir() and any(output_dir.iterdir()) and resume_checkpoint is None:
            raise FileExistsError(f"Choose a fresh output directory or resume the matched stage: {output_dir}")
        args.split_manifest = str(manifest_path)
        args.manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        args.unit_types = ["character" if args.stage == "characters" else "word"]
        if resume_checkpoint:
            if args.init_from:
                raise ValueError("Use --resume-from-checkpoint to continue an existing stage without --init-from")
            if resume_checkpoint.resolve().parent != output_dir.resolve():
                raise ValueError("Matched resume requires the original stage output directory")
            previous = load_json_config(output_dir / "run_config.json")
            if (previous.get("stage"), previous.get("manifest_sha256")) != (args.stage, args.manifest_sha256):
                raise ValueError("Cannot resume with a changed stage or split manifest")
            if args.extend_iast_vocab and not previous.get("extend_iast_vocab", False):
                raise ValueError("Start a fresh word run to extend the tokenizer of an existing run")
            args.extend_iast_vocab = previous.get("extend_iast_vocab", False)
            args.added_iast_tokens = previous.get("added_iast_tokens", [])
            args.iast_token_ids = previous.get("iast_token_ids", {})
            args.min_token_count = previous.get("min_token_count", 20)
            if args.dynamic_padding and not previous.get("dynamic_padding", False):
                raise ValueError("Start a new run to change target padding")
            args.dynamic_padding = previous.get("dynamic_padding", False)
            args.pretrained = previous["pretrained"]
        elif args.stage == "words":
            if not args.init_from:
                raise ValueError("The words stage requires --init-from pointing to the best TrOCR character export")
            source = resolve_project_path(args.init_from, "", root)
            if source.name != "best" or not (source / "config.json").is_file():
                raise ValueError("--init-from must point to the completed character-stage best directory")
            if load_json_config(source.parent / "run_config.json").get("stage") != "characters":
                raise ValueError("--init-from must come from the matched TrOCR character stage")
            args.pretrained = str(source)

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

    if stage_name:
        train_rows, val_rows = load_comparison_rows(args, root, manifest_path)
        print(f"Loaded shared {args.dataset} {args.stage} split: {manifest_path}")
    elif args.split_manifest:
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

    print(f"Train: {len(train_rows):,} rows | Validation: {len(val_rows):,} rows")
    print(
        f"Batch size: {args.batch_size} | Gradient accumulation: {args.gradient_accumulation_steps} "
        f"| Effective batch size: {args.batch_size * args.gradient_accumulation_steps}"
    )
    print(f"Optimizer: {args.optim} | LR: {args.lr} | Epochs: {args.epochs}")

    if not train_rows or not val_rows:
        raise ValueError("Both train and validation must contain images")
    preprocess_cfg = PreprocessConfig(do_deskew=args.deskew, do_binarize=args.binarize, do_clahe=args.clahe)
    print(f"Preprocessing: deskew={args.deskew} binarize={args.binarize} clahe={args.clahe}")
    model_source = str(resume_checkpoint) if resume_checkpoint and stage_name else args.pretrained
    print(f"Loading processor + model from: {model_source}")
    processor, model = load_trocr(model_source, device)
    configure_training_loss(model)
    if args.extend_iast_vocab:
        if resume_checkpoint:
            validate_decoder_vocabulary(model, processor.tokenizer)
            if not set(args.added_iast_tokens).issubset(processor.tokenizer.get_added_vocab()):
                raise ValueError("Resume checkpoint is missing the saved IAST token extension")
        else:
            args.added_iast_tokens = extend_iast_vocabulary(
                model, processor.tokenizer, train_rows, args.min_token_count
            )
        token_ids = {
            token: idx for token, idx in processor.tokenizer.get_added_vocab().items()
            if token not in processor.tokenizer.all_special_tokens
        }
        if args.iast_token_ids and token_ids != args.iast_token_ids:
            raise ValueError("Resume checkpoint has different IAST token IDs")
        args.iast_token_ids = token_ids
        print(f"IAST tokens added for this run ({len(args.added_iast_tokens)}): {', '.join(args.added_iast_tokens)}")
    generation_length = args.max_target_length + int(bool(stage_name))
    configure_model_for_generation(model, processor, generation_length)
    model.generation_config.num_beams = args.eval_num_beams
    model.generation_config.early_stopping = args.eval_num_beams > 1
    if stage_name:
        validate_targets(processor.tokenizer, train_rows + val_rows, args.max_target_length)

    common_kwargs = dict(
        project_root=root,
        processor=processor,
        preprocess_cfg=preprocess_cfg,
        max_target_length=args.max_target_length,
    )
    train_dataset = LabelCSVDataset(samples=train_rows, dynamic_padding=args.dynamic_padding, **common_kwargs)
    eval_rows = val_rows
    if args.benchmark_eval_samples:
        eval_rows = random.Random(args.seed).sample(val_rows, args.benchmark_eval_samples)
        print(f"Benchmark validation subset: {len(eval_rows)} images")
    eval_dataset = LabelCSVDataset(samples=eval_rows, **common_kwargs)

    output_dir.mkdir(parents=True, exist_ok=True)
    if stage_name and not resume_checkpoint and not args.benchmark_steps:
        shutil.copyfile(manifest_path, output_dir / "split.csv")
    write_run_config(output_dir, args, train_rows, val_rows, device)
    log_path = output_dir / "training_log.jsonl"
    print(f"Detailed per-step/per-eval log: {log_path}")

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=args.gradient_checkpointing,
        optim=args.optim,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.benchmark_steps or -1,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        fp16=args.fp16,
        predict_with_generate=True,
        generation_max_length=generation_length,
        generation_num_beams=args.eval_num_beams,
        eval_strategy="no" if args.benchmark_steps else "epoch",
        save_strategy="no" if args.benchmark_steps else "epoch",
        logging_strategy="steps",
        logging_steps=25,
        save_total_limit=3,
        load_best_model_at_end=not args.benchmark_steps,
        metric_for_best_model="cer",
        greater_is_better=False,
        report_to=["none"],
        seed=args.seed,
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_pin_memory=(device == "cuda"),
        dataloader_persistent_workers=(args.dataloader_persistent_workers and args.dataloader_num_workers > 0),
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processor,
        data_collator=collate_dynamic_targets if args.dynamic_padding else default_data_collator,
        compute_metrics=build_compute_metrics(
            processor, eval_rows,
            output_dir / "predictions.csv" if args.benchmark_eval_samples else None,
        ),
        callbacks=[JsonlLoggingCallback(log_path, args.recovery_steps)],
    )

    if args.benchmark_steps and device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    result = trainer.train(resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint else None)
    if args.benchmark_steps:
        metrics = dict(result.metrics)
        if device == "cuda":
            metrics["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
        if args.benchmark_eval_samples:
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            metrics.update(trainer.evaluate())
            metrics["eval_samples"] = len(eval_rows)
            metrics["rows_sha256"] = hashlib.sha256(json.dumps(eval_rows, default=str).encode()).hexdigest()
            if device == "cuda":
                metrics["eval_peak_mib"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
        print("Benchmark metrics:", metrics)
        with (output_dir / "benchmark_metrics.json").open("w", encoding="utf-8") as stream:
            json.dump(metrics, stream, indent=2)
        return

    export = output_dir / ("best" if stage_name else "final")
    print(f"Saving best validation-CER model + processor to {export}")
    trainer.save_model(str(export))
    processor.save_pretrained(str(export))

    metrics = trainer.evaluate(eval_dataset)
    print("Final validation metrics:", metrics)
    with open(output_dir / "final_eval_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
