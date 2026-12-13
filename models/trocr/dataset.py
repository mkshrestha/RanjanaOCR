"""
dataset.py

Reads the centralized annotation file (`datasets/annotations/labels.csv`) and
builds train/validation/test samples for TrOCR fine-tuning and evaluation.

Supports both:
1. Line-range slicing + class-stratified per-label holdout (original Stage 1 workflow)
2. Shared split manifest loading (`datasets/splits/shared_splits.csv`) for direct,
   leak-free comparison against CRNN.
"""

from __future__ import annotations

import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from models.trocr.preprocessing import PreprocessConfig, preprocess_image  # noqa: E402
from utils.paths import get_dataset_paths, get_project_root, resolve_image_path  # noqa: E402
from utils.text import normalize_text  # noqa: E402

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # allows CSV/split smoke tests without torch installed
    torch = None
    Dataset = object


def load_label_rows(
    labels_csv: Path,
    start_line: int = 0,
    end_line: int | None = None,
) -> list[tuple[str, str]]:
    """
    Read (image_path, label) pairs from labels.csv, sliced by data-row index
    (0-indexed, header excluded). end_line=None means "through end of file".
    """
    with open(labels_csv, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        rows = [(r[0], r[1]) for r in reader]

    n = len(rows)
    if start_line < 0 or start_line > n:
        raise ValueError(f"--start-line {start_line} out of range (file has {n} data rows)")
    end = n if end_line is None else min(end_line, n)
    if end <= start_line:
        raise ValueError(f"--start-line {start_line} / --end-line {end_line} selects zero rows")
    return rows[start_line:end]


def load_split_rows(
    split_manifest: Path,
    split: str,
    normalization: str = "NFC",
    strip_edges: bool = True,
) -> list[tuple[str, str]]:
    """Read (image_path, label) pairs belonging to `split` from shared_splits.csv."""
    target_split = split.lower()
    if target_split not in {"train", "validation", "test"}:
        raise ValueError(f"Unsupported split {split!r}; expected train, validation, or test")
    with open(split_manifest, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            if (row.get("split") or "").strip().lower() == target_split:
                image_path = (row.get("image_path") or "").strip().replace("\\", "/")
                label = normalize_text(row.get("label") or "", normalization, strip_edges)
                if image_path and label:
                    rows.append((image_path, label))
    if not rows:
        raise ValueError(f"No rows found for split={split!r} in {split_manifest}")
    return rows


def infer_unit_type(image_path: str) -> str:
    normalized = image_path.replace("\\", "/")
    if "/characters/" in normalized:
        return "character"
    if "/words/" in normalized:
        return "word"
    return "unknown"


def filter_by_unit_type(rows: list[tuple[str, str]], unit_types: tuple[str, ...]) -> list[tuple[str, str]]:
    return [(path, label) for path, label in rows if infer_unit_type(path) in unit_types]


def stratified_holdout(
    rows: list[tuple[str, str]],
    holdout_per_class: int = 1,
    seed: int = 42,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """
    Splits by label (not by unit_id), holding out at most `holdout_per_class`
    examples per distinct label for validation. Classes with too few examples
    stay entirely in train so no class has zero training examples.
    """
    rng = random.Random(seed)
    by_label: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for path, label in rows:
        by_label[label].append((path, label))

    train, val = [], []
    skipped_classes = 0
    for label, items in by_label.items():
        shuffled = items[:]
        rng.shuffle(shuffled)
        if len(shuffled) <= holdout_per_class:
            train.extend(shuffled)
            skipped_classes += 1
            continue
        val.extend(shuffled[:holdout_per_class])
        train.extend(shuffled[holdout_per_class:])

    rng.shuffle(train)
    if skipped_classes:
        print(
            f"[stratified_holdout] {skipped_classes} class(es) had <= {holdout_per_class} "
            f"example(s) and were kept entirely in train (no validation example held out for them)."
        )
    return train, val


class LabelCSVDataset(Dataset):
    def __init__(
        self,
        samples: list[tuple[str, str]],
        project_root: Path,
        processor,
        preprocess_cfg: PreprocessConfig = PreprocessConfig(),
        max_target_length: int = 24,
        dynamic_padding: bool = False,
    ):
        if not samples:
            raise ValueError("LabelCSVDataset got an empty sample list.")
        self.samples = samples
        self.project_root = Path(project_root)
        self.processor = processor
        self.preprocess_cfg = preprocess_cfg
        self.max_target_length = max_target_length
        self.dynamic_padding = dynamic_padding

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        image_path, label = self.samples[idx]
        resolved_path = resolve_image_path(image_path, self.project_root)
        with Image.open(resolved_path) as raw_img:
            image = preprocess_image(raw_img, self.preprocess_cfg)

        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)

        tokenized = self.processor.tokenizer(
            label,
            padding=False if self.dynamic_padding else "max_length",
            max_length=self.max_target_length,
            truncation=True,
        )
        labels = [
            tok_id if tok_id != self.processor.tokenizer.pad_token_id else -100
            for tok_id in tokenized.input_ids
        ]

        return {
            "pixel_values": pixel_values,
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def collate_dynamic_targets(samples: list[dict]) -> dict:
    return {
        "pixel_values": torch.stack([sample["pixel_values"] for sample in samples]),
        "labels": torch.nn.utils.rnn.pad_sequence(
            [sample["labels"] for sample in samples], batch_first=True, padding_value=-100
        ),
    }


if __name__ == "__main__":
    root = get_project_root(Path(__file__))
    labels_csv = get_dataset_paths(root).labels_csv
    rows = load_label_rows(labels_csv)
    print(f"Total rows in {labels_csv}: {len(rows)}")

    chars = filter_by_unit_type(rows, ("character",))
    words = filter_by_unit_type(rows, ("word",))
    print(f"Character rows: {len(chars)} | Word rows: {len(words)}")

    subset = chars if chars else words[:500]
    train, val = stratified_holdout(subset, holdout_per_class=1)
    train_labels = {label for _, label in train}
    val_labels = {label for _, label in val}
    all_labels = {label for _, label in subset}
    print(f"Train: {len(train)} rows, {len(train_labels)} distinct classes")
    print(f"Val:   {len(val)} rows, {len(val_labels)} distinct classes")
    print(f"Classes missing from train entirely: {len(all_labels - train_labels)}")
