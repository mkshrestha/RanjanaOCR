"""Train CRNN with CTC; no training is started unless this entrypoint is run."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import CTCLoss
from torch.utils.data import DataLoader

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from evaluation.metrics import calculate_metrics  # noqa: E402
from models.crnn.data import (  # noqa: E402
    OCRDataset,
    build_vocabulary,
    collate_batch,
    create_group_splits,
    inspect_dataset,
    load_samples,
    load_split_manifest,
    write_split_manifest,
)
from models.crnn.decoding import greedy_decode  # noqa: E402
from models.crnn.model import ctc_minimum_steps  # noqa: E402
from models.crnn.runtime import build_model, load_checkpoint, load_config, save_checkpoint, set_seed  # noqa: E402
from models.trocr.dataset import stratified_holdout  # noqa: E402
from utils.paths import get_project_root, resolve_project_path  # noqa: E402

PROJECT_ROOT = get_project_root(Path(__file__))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "crnn.json")
    parser.add_argument("--labels-csv", type=Path, default=None)
    parser.add_argument("--metadata-csv", type=Path, default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--stage", choices=("mixed", "characters", "words"), default="mixed")
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--resume-from", type=Path)
    checkpoint.add_argument("--init-from", type=Path, help="Character-stage checkpoint for the word stage")
    parser.add_argument("--dataset", choices=("rendered", "photographed"), default="rendered")
    pending = parser.add_mutually_exclusive_group()
    pending.add_argument("--defer-validation", action="store_true", help="Save the first photo epochs for later validation")
    pending.add_argument("--replay-from", type=Path, help="Validate deferred photo epochs before continuing")
    args = parser.parse_args()
    if (args.defer_validation or args.replay_from) and (args.dataset != "photographed" or args.resume_from):
        parser.error("Deferred validation requires a fresh photographed character run")
    if args.dataset == "photographed":
        if args.stage != "characters" or args.labels_csv or args.metadata_csv or args.split_manifest:
            parser.error("Photographed training requires --stage characters and the independent capture manifests")
    if args.stage == "words" and not (args.init_from or args.resume_from):
        parser.error("--stage words requires --init-from or --resume-from")
    if args.init_from and args.stage != "words":
        parser.error("--init-from requires --stage words")
    if args.stage != "mixed" and args.split_manifest:
        parser.error("Staged runs save their split manifest in the output directory")
    return args


def _dataset(samples, root, vocabulary, config):
    return OCRDataset(
        samples,
        root,
        vocabulary,
        image_height=int(config["image_height"]),
        max_width=int(config["max_width"]),
        clahe=bool(config["clahe"]),
        clahe_clip_limit=float(config["clahe_clip_limit"]),
        clahe_grid_size=tuple(config["clahe_grid_size"]),
    )


def _seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def _loader(dataset, batch_size: int, workers: int, shuffle: bool, seed: int, device: torch.device):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        collate_fn=collate_batch,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        worker_init_fn=_seed_worker,
        generator=generator,
        drop_last=False,
    )


def _run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    amp: bool,
    grad_clip: float,
    train: bool,
    normalization: str,
    strip_edges: bool,
) -> tuple[float, dict[str, Any] | None]:
    model.train(train)
    total_loss, total_samples = 0.0, 0
    refs: list[str] = []
    preds: list[str] = []
    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        widths = batch["widths"]
        targets = batch["targets"].to(device)
        target_lengths = batch["target_lengths"]
        input_lengths = model.output_lengths(widths)
        if torch.any(input_lengths < target_lengths + 0):
            raise ValueError("CTC input length is shorter than target length; inspect image width/label length")

        if train:
            optimizer.zero_grad(set_to_none=True)
        autocast_enabled = amp and device.type == "cuda"
        with torch.set_grad_enabled(train):
            with torch.autocast(device_type=device.type, enabled=autocast_enabled):
                logits = model(images)
            log_probs = logits.float().log_softmax(dim=-1).transpose(0, 1)
            loss = criterion(log_probs, targets, input_lengths.cpu(), target_lengths.cpu())
            if train:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()

        count = len(batch["labels"])
        total_loss += float(loss.detach().item()) * count
        total_samples += count
        if not train:
            preds.extend(greedy_decode(logits, model._vocabulary, input_lengths))
            refs.extend(batch["labels"])
    mean_loss = total_loss / max(total_samples, 1)
    return mean_loss, calculate_metrics(refs, preds, normalization, strip_edges) if refs else None


def _preflight(datasets: dict[str, OCRDataset], root: Path) -> None:
    for split_name, dataset in datasets.items():
        report = inspect_dataset(dataset.samples, root)
        if report["issues"]:
            example = report["issues"][0]
            raise ValueError(
                f"{split_name} dataset integrity failure ({len(report['issues'])} issues); "
                f"first: {example}"
            )
        for index in range(len(dataset)):
            item = dataset[index]
            minimum = ctc_minimum_steps(item["target"])
            output_steps = max(0, item["width"] // 4)
            if output_steps < minimum:
                raise ValueError(
                    f"CTC alignment impossible for {item['image_path']}: "
                    f"{output_steps} output steps, needs {minimum}; increase max_width or image height"
                )
        print(f"Preflight {split_name}: {len(dataset)} images valid; CTC lengths feasible")


def _checkpoint_payload(
    model,
    optimizer,
    scheduler,
    scaler,
    epoch,
    best_cer,
    config,
    vocabulary,
    history,
    stale_epochs,
    split_fingerprint,
):
    return {
        "format_version": 1,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "epoch": epoch,
        "best_cer": best_cer,
        "config": config,
        "vocabulary": vocabulary,
        "history": history,
        "stale_epochs": stale_epochs,
        "split_fingerprint": split_fingerprint,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }


def _save_curves(path: Path, history: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["validation_loss"] for row in history], label="validation")
    axes[0].set(title="CTC loss", xlabel="Epoch", ylabel="Loss")
    axes[0].legend()
    axes[1].plot(epochs, [row["validation"]["cer"] for row in history], label="validation CER")
    axes[1].plot(epochs, [row["validation"]["wer"] for row in history], label="validation WER")
    axes[1].set(title="Validation error rates", xlabel="Epoch", ylabel="Error rate")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


@torch.no_grad()
def _initialize_from_characters(model, vocabulary, path):
    source, checkpoint = load_checkpoint(path, torch.device("cpu"))
    if checkpoint["config"].get("stage") != "characters":
        raise ValueError(f"Expected a CRNN character-stage checkpoint: {path}")
    model.cnn.load_state_dict(source.cnn.state_dict())
    model.rnn.load_state_dict(source.rnn.state_dict())

    # CTC index zero is blank. Reuse symbol weights by label across vocabularies.
    source_indices = {symbol: index for index, symbol in enumerate(checkpoint["vocabulary"], start=1)}
    model.classifier.weight[0].copy_(source.classifier.weight[0])
    model.classifier.bias[0].copy_(source.classifier.bias[0])
    for index, symbol in enumerate(vocabulary, start=1):
        if symbol in source_indices:
            old_index = source_indices[symbol]
            model.classifier.weight[index].copy_(source.classifier.weight[old_index])
            model.classifier.bias[index].copy_(source.classifier.bias[old_index])


def _photo_settings(config):
    # Data and output paths change when validation becomes available.
    skip = {"labels_csv", "metadata_csv", "split_manifest", "output_dir", "photo_sha256", "epochs"}
    return {k:v for k,v in config.items() if k not in skip}


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    config_path = resolve_project_path(args.config, "configs/crnn.json", root)
    config = load_config(config_path)
    config["stage"] = args.stage
    if args.stage == "characters":
        config["epochs"] = 50
    for key, value in (
        ("epochs", args.epochs),
        ("batch_size", args.batch_size),
        ("learning_rate", args.learning_rate),
        ("num_workers", args.num_workers),
    ):
        if value is not None:
            config[key] = value

    labels_csv = resolve_project_path(
        args.labels_csv, config.get("labels_csv", "datasets/annotations/labels.csv"), root
    )
    metadata_csv = resolve_project_path(
        args.metadata_csv, config.get("metadata_csv", "datasets/metadata/metadata.csv"), root
    )
    output_default = (
        config.get("output_dir", "outputs/crnn/checkpoints/default")
        if args.stage == "mixed" else f"outputs/crnn/{args.stage}"
    )
    if args.dataset == "photographed":
        from models.photo_data import manifest
        labels_csv = metadata_csv = manifest(root, training_only=args.defer_validation)
        config["photo_sha256"] = hashlib.sha256(labels_csv.read_bytes()).hexdigest()
        output_default = "outputs/photographed/crnn/stage1_characters"
        if args.defer_validation:
            output_default += "_pending"
            config["epochs"] = min(int(config["epochs"]), int(config["scheduler_patience"]) + 1)
        config.update(dataset=args.dataset, labels_csv=labels_csv.relative_to(root).as_posix(),
                      metadata_csv=metadata_csv.relative_to(root).as_posix())
    output_dir = resolve_project_path(args.output_dir, output_default, root)
    if args.resume_from is None and output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}; choose a fresh --output-dir")
    split_manifest = resolve_project_path(
        args.split_manifest, config.get("split_manifest", "datasets/splits/shared_splits.csv"), root
    ) if args.stage == "mixed" else output_dir / "split.csv"
    seed = int(config["seed"])
    set_seed(seed)

    samples = load_samples(
        labels_csv, metadata_csv, config["unicode_normalization"], config["strip_edge_whitespace"]
    )
    split_names = ("train",) if args.defer_validation else ("train", "validation")
    character_labels = []
    if args.dataset == "photographed":
        assignments = load_split_manifest(labels_csv, samples, character_holdout=True)
    elif args.stage == "characters":
        samples = sorted(
            (sample for sample in samples if sample.group_key.startswith("unit:C")),
            key=lambda sample: sample.image_path,
        )
        _, validation = stratified_holdout([(s.image_path, s.label) for s in samples], seed=seed)
        held_out = {path for path, _ in validation}
        assignments = {s.image_path: "validation" if s.image_path in held_out else "train" for s in samples}
    elif args.stage == "words":
        # Include characters when allocating groups so words seen in pretraining
        # cannot enter word validation. Only word images enter this stage.
        corpus = [sample for sample in samples if sample.group_key.startswith(("unit:C", "unit:W"))]
        character_labels = [s.label for s in corpus if s.group_key.startswith("unit:C")]
        assignments = create_group_splits(corpus, None, seed, (0.9, 0.1, 0.0))
        samples = [sample for sample in corpus if sample.group_key.startswith("unit:W")]
    else:
        split_names += ("test",)
        if split_manifest.is_file():
            assignments = load_split_manifest(
                split_manifest, samples, config["unicode_normalization"], config["strip_edge_whitespace"]
            )
        else:
            assignments = create_group_splits(
                samples,
                split_manifest,
                seed,
                (float(config["train_ratio"]), float(config["validation_ratio"]), float(config["test_ratio"])),
            )
    split_samples = {name: [s for s in samples if assignments[s.image_path] == name] for name in split_names}
    for name, rows in split_samples.items():
        if not rows:
            raise ValueError(f"The {args.stage} stage has no {name} samples")
    vocabulary = build_vocabulary(character_labels + [sample.label for sample in split_samples["train"]])
    vocabulary_set = set(vocabulary)
    print(f"{args.stage}: " + " | ".join(f"{name}={len(rows):,} images" for name, rows in split_samples.items()))
    if args.stage != "mixed":
        config["split_manifest"] = str(split_manifest.relative_to(root) if split_manifest.is_relative_to(root) else split_manifest)
    split_fingerprint = hashlib.sha256(
        "\n".join(f"{sample.image_path}\t{sample.label}\t{assignments[sample.image_path]}" for sample in samples).encode(
            "utf-8"
        )
    ).hexdigest()
    unsupported = [
        (s.image_path, sorted(set(s.label) - vocabulary_set))
        for name in split_names[1:]
        for s in split_samples[name]
        if set(s.label) - vocabulary_set
    ]
    if unsupported:
        raise ValueError(f"Validation/test contains characters absent from training vocabulary: {unsupported[0]}")

    datasets = {name: _dataset(rows, root, vocabulary, config) for name, rows in split_samples.items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config, vocabulary)
    if args.init_from:
        init_path = resolve_project_path(args.init_from, "", root)
        _initialize_from_characters(model, vocabulary, init_path)
        config["initialized_from"] = str(init_path)
        print(f"Initialized weights from {init_path}")
    model.to(device)
    model._vocabulary = vocabulary
    _preflight(datasets, root)

    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "best.pt"
    last_path = output_dir / "last.pt"

    train_loader = _loader(datasets["train"], int(config["batch_size"]), int(config["num_workers"]), True, seed, device)
    val_loader = None if args.defer_validation else _loader(
        datasets["validation"], int(config["batch_size"]), int(config["num_workers"]), False, seed, device
    )
    criterion = CTCLoss(blank=0, zero_infinity=True, reduction="mean")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"])
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=int(config["scheduler_patience"]), factor=0.5
    )
    use_amp = bool(config["amp"] and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    history: list[dict[str, Any]] = []
    start_epoch, best_cer, stale_epochs = 1, float("inf"), 0
    if args.resume_from:
        resume_path = resolve_project_path(args.resume_from, "", root)
        if not best_path.is_file():
            raise FileNotFoundError(
                "Resume requires the same output directory to retain best.pt; "
                "set --output-dir to the run directory containing best.pt and last.pt"
            )
        state = torch.load(resume_path, map_location=device, weights_only=False)
        if state["config"].get("stage", "mixed") != args.stage:
            raise ValueError("Cannot resume: checkpoint was created for a different training stage")
        if "initialized_from" in state["config"]:
            config["initialized_from"] = state["config"]["initialized_from"]
        if state["vocabulary"] != vocabulary:
            raise ValueError("Cannot resume: current training vocabulary differs from checkpoint")
        if args.dataset == "photographed" and state["config"].get("photo_sha256") != config["photo_sha256"]:
            raise ValueError("Photo data changed since checkpoint")
        if state.get("split_fingerprint") != split_fingerprint:
            raise ValueError("Cannot resume: current data/split manifest differs from checkpoint")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        if state.get("scaler_state"):
            scaler.load_state_dict(state["scaler_state"])
        if state.get("python_rng_state") is not None:
            random.setstate(state["python_rng_state"])
        if state.get("numpy_rng_state") is not None:
            np.random.set_state(state["numpy_rng_state"])
        if state.get("torch_rng_state") is not None:
            torch.set_rng_state(state["torch_rng_state"].cpu())
        if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all([rng_state.cpu() for rng_state in state["cuda_rng_state"]])
        history = state.get("history", [])
        start_epoch = int(state["epoch"]) + 1
        best_cer = float(state["best_cer"])
        stale_epochs = int(state.get("stale_epochs", 0))
        print(f"Resuming at epoch {start_epoch} from {resume_path}")

    replay = []
    if args.replay_from:
        pending_dir = resolve_project_path(args.replay_from, "", root)
        replay = sorted(pending_dir.glob("epoch-*.pt"))
        if not replay or len(replay) > min(config["epochs"], int(config["scheduler_patience"]) + 1):
            raise ValueError("Invalid number of deferred checkpoints")
        if replay != [pending_dir / f"epoch-{i:03}.pt" for i in range(1, len(replay)+1)]:
            raise ValueError("Deferred epochs must start at 1 and be consecutive")
        train_hash = hashlib.sha256(manifest(root, training_only=True).read_bytes()).hexdigest()
    if args.dataset == "photographed":
        split_manifest.write_bytes(labels_csv.read_bytes())
    elif args.stage != "mixed":
        write_split_manifest(split_manifest, samples, assignments)
    history_path = output_dir / "history.jsonl"
    with history_path.open("w", encoding="utf-8") as handle:
        for row in history:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    run_info = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(root),
        "config_path": str(config_path),
        "labels_csv": str(labels_csv),
        "metadata_csv": str(metadata_csv),
        "split_manifest": str(split_manifest),
        "output_dir": str(output_dir),
        "split_sizes": {name: len(rows) for name, rows in split_samples.items()},
        "vocabulary_size": len(vocabulary),
        "config": config,
        "device": str(device),
        "cuda_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_info, handle, ensure_ascii=False, indent=2)

    patience = int(config["early_stopping_patience"])
    for epoch in range(start_epoch, int(config["epochs"]) + 1):
        started = time.perf_counter()
        prior_seconds = 0.0
        if epoch <= len(replay):
            saved = torch.load(replay[epoch-1], map_location="cpu", weights_only=False)
            if (saved["epoch"] != epoch or saved["config"]["photo_sha256"] != train_hash
                    or saved["vocabulary"] != vocabulary or saved["settings"] != _photo_settings(config)):
                raise ValueError("Deferred training data or settings changed")
            model.load_state_dict(saved["model_state"])
            optimizer.load_state_dict(saved["optimizer_state"])
            if saved["scaler_state"]:
                scaler.load_state_dict(saved["scaler_state"])
            train_loader.generator.set_state(saved["loader_rng"])
            random.setstate(saved["python_rng_state"])
            np.random.set_state(saved["numpy_rng_state"])
            torch.set_rng_state(saved["torch_rng_state"])
            if torch.cuda.is_available() and saved["cuda_rng_state"]:
                torch.cuda.set_rng_state_all(saved["cuda_rng_state"])
            train_loss = saved["train_loss"]
            prior_seconds = saved["train_seconds"]
            print(f"Validating saved epoch {epoch}")
        else:
            train_loss, _ = _run_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                scaler,
                device,
                use_amp,
                float(config["gradient_clip_norm"]),
                True,
                config["unicode_normalization"],
                config["strip_edge_whitespace"],
            )
        if args.defer_validation:
            snapshot = _checkpoint_payload(model, optimizer, scheduler, scaler, epoch, best_cer,
                                           config, vocabulary, history, stale_epochs, split_fingerprint)
            snapshot.update(train_loss=train_loss, train_seconds=time.perf_counter()-started,
                            settings=_photo_settings(config), loader_rng=train_loader.generator.get_state())
            save_checkpoint(output_dir / f"epoch-{epoch:03}.pt", snapshot)
            print(f"Saved epoch {epoch}, train loss {train_loss:.5f}. Validation pending.")
            continue
        val_loss, val_metrics = _run_epoch(
            model,
            val_loader,
            criterion,
            optimizer,
            scaler,
            device,
            use_amp,
            float(config["gradient_clip_norm"]),
            False,
            config["unicode_normalization"],
            config["strip_edge_whitespace"],
        )
        assert val_metrics is not None
        scheduler.step(float(val_metrics["cer"]))
        epoch_row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "validation": val_metrics,
            "epoch_seconds": prior_seconds + time.perf_counter() - started,
        }
        history.append(epoch_row)
        print(
            f"epoch={epoch} train_loss={train_loss:.5f} val_loss={val_loss:.5f} "
            f"val_CER={val_metrics['cer']:.5f} val_WER={val_metrics['wer']:.5f} "
            f"exact={val_metrics['exact_match_accuracy']:.4f}"
        )

        if float(val_metrics["cer"]) < best_cer:
            best_cer, stale_epochs = float(val_metrics["cer"]), 0
            save_checkpoint(
                best_path,
                _checkpoint_payload(
                    model, optimizer, scheduler, scaler, epoch, best_cer, config, vocabulary, history, stale_epochs, split_fingerprint
                ),
            )
        else:
            stale_epochs += 1
        save_checkpoint(
            last_path,
            _checkpoint_payload(
                model, optimizer, scheduler, scaler, epoch, best_cer, config, vocabulary, history, stale_epochs, split_fingerprint
            ),
        )
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(epoch_row, ensure_ascii=False) + "\n")
        if args.stage != "characters" and stale_epochs >= patience:
            print(f"Early stopping after {stale_epochs} epochs without improved validation CER")
            break

    if args.defer_validation:
        print("Paused for Capture 2. Keep all pending checkpoints for validation.")
        return
    _save_curves(output_dir / "training_curves.png", history)
    print(f"Training finished. Best checkpoint: {best_path}")
    if args.stage == "mixed":
        print("No test-set evaluation is performed during training; run models/crnn/evaluate.py after model selection.")


if __name__ == "__main__":
    main()
