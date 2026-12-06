"""Shared configuration, checkpoint, and model-construction helpers for CRNN."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from models.crnn.model import CRNN  # noqa: E402
from utils.config import load_json_config  # noqa: E402
from utils.seed import set_seed as _shared_set_seed  # noqa: E402


def load_config(path: Path) -> dict[str, Any]:
    config = load_json_config(path)
    required = {
        "seed",
        "image_height",
        "max_width",
        "clahe",
        "clahe_clip_limit",
        "clahe_grid_size",
        "channels",
        "lstm_hidden_size",
        "lstm_layers",
        "dropout",
        "batch_size",
        "epochs",
        "learning_rate",
        "weight_decay",
        "gradient_clip_norm",
        "early_stopping_patience",
        "scheduler_patience",
        "num_workers",
        "amp",
        "train_ratio",
        "validation_ratio",
        "test_ratio",
        "unicode_normalization",
        "strip_edge_whitespace",
    }
    missing = required - config.keys()
    if missing:
        raise ValueError(f"Configuration is missing required fields: {sorted(missing)}")
    if config.get("unicode_normalization", "NFC") not in {"NFC", "NFD", "NFKC", "NFKD"}:
        raise ValueError("unicode_normalization must be NFC, NFD, NFKC, or NFKD")
    if int(config["image_height"]) < 16 or int(config["max_width"]) < 4:
        raise ValueError("image_height must be >=16 and max_width must be >=4 for the CNN pooling stages")
    if int(config["batch_size"]) < 1 or int(config["epochs"]) < 1 or int(config["num_workers"]) < 0:
        raise ValueError("batch_size/epochs must be positive and num_workers cannot be negative")
    ratios = (float(config["train_ratio"]), float(config["validation_ratio"]), float(config["test_ratio"]))
    if any(value <= 0 for value in ratios) or abs(sum(ratios) - 1.0) > 1e-8:
        raise ValueError("train/validation/test ratios must be positive and sum to 1")
    return config


def set_seed(seed: int) -> None:
    _shared_set_seed(seed, deterministic_torch=True)


def build_model(config: dict[str, Any], vocabulary: list[str]) -> CRNN:
    return CRNN(
        num_classes=len(vocabulary) + 1,
        channels=tuple(config.get("channels", (64, 128, 256, 256))),
        hidden_size=int(config.get("lstm_hidden_size", 256)),
        lstm_layers=int(config.get("lstm_layers", 2)),
        dropout=float(config.get("dropout", 0.2)),
    )


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Write atomically so an interrupted save cannot corrupt the last checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path: Path, device: torch.device) -> tuple[CRNN, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state" not in checkpoint or "vocabulary" not in checkpoint:
        raise ValueError(f"Not a CRNN checkpoint: {path}")
    model = build_model(checkpoint["config"], checkpoint["vocabulary"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, checkpoint
