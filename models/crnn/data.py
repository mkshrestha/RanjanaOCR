"""Dataset reading, group-aware splits, image preprocessing, and batching for CRNN."""

from __future__ import annotations

import csv
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.image import apply_clahe, ensure_light_background, flatten_to_rgb  # noqa: E402
from utils.paths import resolve_image_path  # noqa: E402
from utils.text import normalize_text  # noqa: E402


@dataclass(frozen=True)
class Sample:
    image_path: str
    label: str
    group_key: str
    sample_id: str = ""
    source_text: str = ""


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _fallback_group(image_path: str) -> str:
    """Infer a text-unit key from this project's generated filenames."""
    normalized = image_path.replace("\\", "/")
    parent = normalized.rsplit("/", 2)[-2] if "/" in normalized else ""
    unit_match = re.match(r"([A-Z]\d+)_", parent, flags=re.IGNORECASE)
    if unit_match:
        return f"unit:{unit_match.group(1).upper()}"
    return f"image:{normalized}"


def load_samples(
    labels_csv: Path,
    metadata_csv: Path | None = None,
    normalization: str = "NFC",
    strip_edges: bool = True,
) -> list[Sample]:
    """Load labels.csv (image_path,label), optionally joining project metadata."""
    rows = _read_csv(labels_csv)
    if not rows or not {"image_path", "label"}.issubset(rows[0]):
        raise ValueError(f"Expected headers image_path,label in {labels_csv}")

    metadata: dict[str, dict[str, str]] = {}
    if metadata_csv is not None and metadata_csv.is_file():
        for row in _read_csv(metadata_csv):
            path = (row.get("image_path") or "").replace("\\", "/")
            if path:
                if path in metadata:
                    raise ValueError(f"Duplicate image_path in metadata: {path}")
                metadata[path] = row

    samples: list[Sample] = []
    for row_number, row in enumerate(rows, start=2):
        image_path = (row.get("image_path") or "").strip().replace("\\", "/")
        label = normalize_text(row.get("label") or "", normalization, strip_edges)
        if not image_path:
            raise ValueError(f"Empty image_path at {labels_csv}:{row_number}")
        if not label:
            raise ValueError(f"Empty transcription at {labels_csv}:{row_number}")
        meta = metadata.get(image_path, {})
        unit_id = (meta.get("unit_id") or "").strip()
        group_key = f"unit:{unit_id}" if unit_id else _fallback_group(image_path)
        source_text = normalize_text(meta.get("source_text") or "", "NFC", True)
        samples.append(Sample(image_path, label, group_key, meta.get("sample_id", ""), source_text))
    if not samples:
        raise ValueError(f"No usable rows in {labels_csv}")
    duplicates = [path for path, count in Counter(s.image_path for s in samples).items() if count > 1]
    if duplicates:
        raise ValueError(f"Duplicate image_path rows in labels CSV (first: {duplicates[0]})")
    sample_ids = [s.sample_id for s in samples if s.sample_id]
    duplicate_ids = [sample_id for sample_id, count in Counter(sample_ids).items() if count > 1]
    if duplicate_ids:
        raise ValueError(f"Duplicate sample_id in metadata (first: {duplicate_ids[0]})")
    return samples


def load_split_manifest(
    path: Path,
    samples: list[Sample],
    normalization: str = "NFC",
    strip_edges: bool = True,
    *,
    character_holdout: bool = False,
) -> dict[str, str]:
    rows = _read_csv(path)
    required = {"image_path", "split", "group_key"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Split manifest must have columns {sorted(required)}: {path}")
    expected = {s.image_path: s for s in samples}
    assignments: dict[str, str] = {}
    group_splits: dict[str, set[str]] = defaultdict(set)
    source_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        image_path = (row.get("image_path") or "").replace("\\", "/")
        split = (row.get("split") or "").lower()
        if image_path not in expected:
            raise ValueError(f"Manifest contains unknown image_path: {image_path}")
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Invalid split {split!r} for {image_path}")
        if image_path in assignments:
            raise ValueError(f"Duplicate manifest entry: {image_path}")
        sample = expected[image_path]
        group_key = row.get("group_key", "")
        if group_key != sample.group_key:
            raise ValueError(f"Manifest group_key mismatch for {image_path}")
        if group_key.startswith("unit:C") and split != "train" and not character_holdout:
            raise ValueError(
                f"Character samples must be in training. Remove the outdated split manifest {path} "
                "and regenerate it."
            )
        if row.get("label") and normalize_text(row["label"], normalization, strip_edges) != sample.label:
            raise ValueError(f"Manifest label mismatch for {image_path}")
        assignments[image_path] = split
        if not character_holdout:
            group_splits[group_key].add(split)
            if sample.source_text:
                source_splits[sample.source_text].add(split)
    missing = set(expected) - set(assignments)
    if missing:
        raise ValueError(f"Manifest is missing {len(missing)} samples (first: {next(iter(missing))})")
    leaking = [key for key, splits in group_splits.items() if len(splits) > 1]
    if leaking:
        raise ValueError(f"Group leakage: {len(leaking)} group(s) span multiple splits; first={leaking[0]}")
    if any(len(splits) > 1 for splits in source_splits.values()):
        raise ValueError(f"Repeated source text spans multiple splits in {path}; regenerate the split manifest")
    return assignments


def create_group_splits(
    samples: list[Sample],
    manifest_path: Path | None,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> dict[str, str]:
    """Keep characters in train and split words without separating repeated source text."""
    if abs(sum(ratios) - 1.0) > 1e-8 or min(ratios[:2]) <= 0 or ratios[2] < 0:
        raise ValueError("Train and validation ratios must be positive, test nonnegative, and ratios must sum to 1")
    has_test = ratios[2] > 0
    min_groups = 3 if has_test else 2
    split_names = ("train", "validation", "test")
    groups_by_type: dict[str, list[str]] = defaultdict(list)
    group_types: dict[str, str] = {}
    for group in sorted({sample.group_key for sample in samples}):
        if group.startswith("unit:C"):
            unit_type = "character"
        elif group.startswith("unit:W"):
            unit_type = "word"
        else:
            unit_type = "other"
        groups_by_type[unit_type].append(group)
        group_types[group] = unit_type

    rng = random.Random(seed)
    quotas: dict[str, dict[str, int]] = {}
    preferences: dict[str, str] = {}
    for unit_type, groups in sorted(groups_by_type.items()):
        if unit_type == "character":
            quotas[unit_type] = {"train": len(groups), "validation": 0, "test": 0}
            preferences.update(dict.fromkeys(groups, "train"))
            continue
        if len(groups) < min_groups:
            raise ValueError(
                f"At least {min_groups} independent {unit_type} units are required for the requested splits"
            )
        rng.shuffle(groups)
        n_train = min(max(round(len(groups) * ratios[0]), 1), len(groups) - min_groups + 1)
        n_validation = len(groups) - n_train
        if has_test:
            n_validation = min(max(round(len(groups) * ratios[1]), 1), n_validation - 1)
        sizes = (n_train, n_validation, len(groups) - n_train - n_validation)
        quotas[unit_type] = dict(zip(split_names, sizes))
        offset = 0
        for split, size in zip(split_names, sizes):
            preferences.update(dict.fromkeys(groups[offset : offset + size], split))
            offset += size

    sources: dict[str, set[str]] = defaultdict(set)
    group_sources: dict[str, str] = {}
    for sample in samples:
        if sample.source_text:
            prior = group_sources.setdefault(sample.group_key, sample.source_text)
            if prior != sample.source_text:
                raise ValueError(f"Conflicting source text for {sample.group_key}")
            sources[sample.source_text].add(sample.group_key)

    # Allocate repeated spellings before single units so all IDs for a spelling
    # stay together, including spellings in both vocabularies.
    repeated = sorted(
        (groups for groups in sources.values() if len(groups) > 1),
        key=lambda groups: (-len(groups), min(groups)),
    )
    group_assignments: dict[str, str] = {}
    for groups in repeated:
        required = Counter(group_types[group] for group in groups)
        preferred = Counter(preferences[group] for group in groups)
        candidates = [
            split for split in split_names
            if all(quotas[unit_type][split] >= count for unit_type, count in required.items())
        ]
        if not candidates:
            raise ValueError("Cannot fit repeated source text within the configured split quotas")
        split = max(candidates, key=preferred.__getitem__)
        group_assignments.update(dict.fromkeys(groups, split))
        for unit_type, count in required.items():
            quotas[unit_type][split] -= count

    for unit_type, groups in sorted(groups_by_type.items()):
        remaining = [group for group in groups if group not in group_assignments]
        offset = 0
        for split in split_names:
            end = offset + quotas[unit_type][split]
            group_assignments.update(dict.fromkeys(remaining[offset:end], split))
            offset = end

    by_path = {sample.image_path: group_assignments[sample.group_key] for sample in samples}
    if manifest_path is not None:
        write_split_manifest(manifest_path, samples, by_path)
    return by_path


def write_split_manifest(path: Path, samples: list[Sample], assignments: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_path", "label", "group_key", "split"])
        writer.writeheader()
        for sample in samples:
            writer.writerow(
                {
                    "image_path": sample.image_path,
                    "label": sample.label,
                    "group_key": sample.group_key,
                    "split": assignments[sample.image_path],
                }
            )
    temporary.replace(path)


def inspect_dataset(
    samples: list[Sample],
    project_root: Path,
    vocab: set[str] | None = None,
) -> dict[str, Any]:
    """Read-only integrity check; checks missing, duplicate, corrupt and unsupported samples."""
    issues: list[dict[str, str]] = []
    seen_resolved: dict[Path, str] = {}
    for sample in samples:
        path = resolve_image_path(sample.image_path, project_root).resolve()
        if path in seen_resolved:
            issues.append(
                {
                    "kind": "duplicate_image",
                    "path": sample.image_path,
                    "detail": f"same file as {seen_resolved[path]}",
                }
            )
        else:
            seen_resolved[path] = sample.image_path
        if not path.is_file():
            issues.append({"kind": "missing_image", "path": sample.image_path, "detail": "file not found"})
            continue
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as exc:
            issues.append({"kind": "corrupt_image", "path": sample.image_path, "detail": str(exc)})
        if vocab is not None:
            unknown = sorted(set(sample.label) - vocab)
            if unknown:
                issues.append(
                    {
                        "kind": "unsupported_characters",
                        "path": sample.image_path,
                        "detail": " ".join(repr(char) for char in unknown),
                    }
                )
    return {
        "samples": len(samples),
        "unique_groups": len({s.group_key for s in samples}),
        "issues": issues,
        "valid": not issues,
    }


def build_vocabulary(labels: list[str]) -> list[str]:
    return sorted({character for label in labels for character in label})


def _prepare_image(
    image: Image.Image,
    image_height: int,
    max_width: int,
    clahe: bool,
    clip_limit: float,
    grid_size: tuple[int, int],
) -> torch.Tensor:
    image = ImageOps.exif_transpose(image)
    rgb = flatten_to_rgb(image, bg=255)
    gray = np.asarray(rgb.convert("L"))
    gray = ensure_light_background(gray)
    if clahe:
        gray = apply_clahe(gray, clip_limit=clip_limit, tile_grid_size=grid_size)

    h, w = gray.shape
    scale = image_height / h
    new_width = max(1, round(w * scale))
    if new_width > max_width:
        scale = max_width / w
        new_width = max_width
    new_height = max(1, min(image_height, round(h * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(gray, (new_width, new_height), interpolation=interpolation)
    canvas = np.full((image_height, new_width), 255, dtype=np.uint8)
    y = (image_height - new_height) // 2
    canvas[y : y + new_height] = resized
    return torch.from_numpy(canvas.copy()).float().div_(255.0).unsqueeze(0)


class OCRDataset(Dataset):
    def __init__(
        self,
        samples: list[Sample],
        project_root: Path,
        vocabulary: list[str],
        image_height: int = 64,
        max_width: int = 1536,
        clahe: bool = True,
        clahe_clip_limit: float = 2.0,
        clahe_grid_size: tuple[int, int] = (8, 8),
    ):
        self.samples = samples
        self.root = Path(project_root)
        self.char_to_id = {char: index + 1 for index, char in enumerate(vocabulary)}
        self.image_height = image_height
        self.max_width = max_width
        self.clahe = clahe
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_grid_size = clahe_grid_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        path = resolve_image_path(sample.image_path, self.root)
        try:
            with Image.open(path) as source:
                tensor = _prepare_image(
                    source,
                    self.image_height,
                    self.max_width,
                    self.clahe,
                    self.clahe_clip_limit,
                    self.clahe_grid_size,
                )
        except Exception as exc:
            raise RuntimeError(f"Could not load {sample.image_path}: {exc}") from exc
        unsupported = sorted(set(sample.label) - self.char_to_id.keys())
        if unsupported:
            raise ValueError(f"Unsupported characters in {sample.image_path}: {unsupported!r}")
        target = torch.tensor([self.char_to_id[char] for char in sample.label], dtype=torch.long)
        return {
            "image": tensor,
            "width": tensor.shape[-1],
            "target": target,
            "label": sample.label,
            "image_path": sample.image_path,
            "sample_id": sample.sample_id,
        }


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    height = batch[0]["image"].shape[-2]
    max_width = max(item["width"] for item in batch)
    canvas = torch.ones((len(batch), 1, height, max_width), dtype=torch.float32)
    widths = torch.empty(len(batch), dtype=torch.long)
    targets = []
    target_lengths = []
    for index, item in enumerate(batch):
        image = item["image"]
        canvas[index, :, :, : image.shape[-1]] = image
        widths[index] = item["width"]
        targets.append(item["target"])
        target_lengths.append(item["target"].numel())
    return {
        "images": canvas,
        "widths": widths,
        "targets": torch.cat(targets),
        "target_lengths": torch.tensor(target_lengths, dtype=torch.long),
        "labels": [item["label"] for item in batch],
        "image_paths": [item["image_path"] for item in batch],
        "sample_ids": [item["sample_id"] for item in batch],
    }
