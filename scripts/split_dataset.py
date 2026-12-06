"""
split_dataset.py

Responsible for exactly one thing in the pipeline:

    metadata.csv (unsplit)  --->  metadata.csv with a `split` column filled
                                   in as train / validation / test

Critical constraint (spec section 18): splitting must happen at the
textual-unit level (unit_id), never at the individual-image level. Every
font variant and every augmented variant of a given word/character must
end up in the *same* split, or the model could see augmented versions of
a test word during training -- data leakage.

This module never touches images. It only reads/rewrites metadata.csv via
MetadataManager, which remains the single source of truth.
"""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

try:
    from metadata_manager import MetadataManager
except ImportError:
    from .metadata_manager import MetadataManager  # type: ignore


class SplitError(Exception):
    """Raised when a split configuration is invalid or cannot be satisfied."""


@dataclass(frozen=True)
class SplitRatios:
    train: float = 0.8
    validation: float = 0.1
    test: float = 0.1

    def __post_init__(self):
        total = self.train + self.validation + self.test
        if abs(total - 1.0) > 1e-6:
            raise SplitError(
                f"train+validation+test must sum to 1.0, got {total}"
            )
        for name, val in (("train", self.train), ("validation", self.validation), ("test", self.test)):
            if val < 0:
                raise SplitError(f"{name} ratio cannot be negative, got {val}")


def _assign_splits(
    unit_ids: list[str],
    ratios: SplitRatios,
    seed: int,
) -> dict[str, str]:
    """
    Deterministically shuffle unit_ids and cut them into train/validation/test
    according to ratios. Every unit_id gets exactly one split assignment.
    """
    ids = sorted(unit_ids)  # sort first so shuffle is deterministic regardless of input order
    rng = random.Random(seed)
    rng.shuffle(ids)

    n = len(ids)
    n_train = round(n * ratios.train)
    n_val = round(n * ratios.validation)
    # remainder goes to test, guarantees every unit is assigned exactly once
    n_val = min(n_val, n - n_train)
    n_test = n - n_train - n_val

    assignment: dict[str, str] = {}
    for uid in ids[:n_train]:
        assignment[uid] = "train"
    for uid in ids[n_train:n_train + n_val]:
        assignment[uid] = "validation"
    for uid in ids[n_train + n_val:]:
        assignment[uid] = "test"

    assert len(assignment) == n
    assert sum(1 for s in assignment.values() if s == "test") == n_test
    return assignment


def split_dataset(
    metadata_csv_path: str,
    labels_csv_path: str,
    ratios: SplitRatios = SplitRatios(),
    seed: int = 42,
    stratify_by_unit_type: bool = True,
) -> dict[str, int]:
    """
    Assign train/validation/test to every sample in metadata.csv, grouped
    by unit_id so all font/augmentation variants of a unit stay together.

    Parameters
    ----------
    stratify_by_unit_type: bool
        If True (default), characters and words are split independently
        and then combined, so e.g. a small character set isn't
        accidentally dumped entirely into one split just because it's a
        minority of unit_ids. Recommended whenever unit_type counts are
        imbalanced.

    Returns
    -------
    dict[str, int]
        Counts of samples (not units) assigned to each split, for
        reporting.
    """
    mgr = MetadataManager(metadata_csv_path, labels_csv_path)
    rows = mgr.rows
    if not rows:
        raise SplitError(f"No rows found in {metadata_csv_path}; nothing to split")

    # unit_id -> unit_type (take the first row seen per unit; unit_type
    # should be constant per unit_id across all its font/augmentation rows)
    unit_types: dict[str, str] = {}
    for row in rows:
        unit_types.setdefault(row.unit_id, row.unit_type)

    if stratify_by_unit_type:
        by_type: dict[str, list[str]] = defaultdict(list)
        for uid, utype in unit_types.items():
            by_type[utype].append(uid)

        assignment: dict[str, str] = {}
        for utype, uids in sorted(by_type.items()):
            # different seed per type (deterministic across Python processes)
            type_offset = int(hashlib.md5(utype.encode("utf-8")).hexdigest()[:8], 16) % 10_000
            type_seed = seed + type_offset
            assignment.update(_assign_splits(uids, ratios, type_seed))
    else:
        assignment = _assign_splits(list(unit_types.keys()), ratios, seed)

    for unit_id, split in assignment.items():
        mgr.set_split(unit_id, split)

    mgr.save()
    mgr.generate_labels()

    counts = {"train": 0, "validation": 0, "test": 0}
    for row in mgr.rows:
        if row.split in counts:
            counts[row.split] += 1
    return counts


def verify_no_leakage(metadata_csv_path: str) -> bool:
    """
    Sanity check: confirm no unit_id spans more than one split.
    Returns True if clean, raises SplitError with details otherwise.
    """
    import csv

    with open(metadata_csv_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    unit_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row.get("split"):
            unit_splits[row["unit_id"]].add(row["split"])

    offenders = {uid: splits for uid, splits in unit_splits.items() if len(splits) > 1}
    if offenders:
        raise SplitError(f"Data leakage detected -- units spanning multiple splits: {offenders}")
    return True


if __name__ == "__main__":
    # Quick manual smoke test: python scripts/split_dataset.py
    project_root = Path(__file__).resolve().parent.parent
    metadata_csv = project_root / "datasets" / "metadata" / "metadata.csv"
    labels_csv = project_root / "datasets" / "annotations" / "labels.csv"

    counts = split_dataset(str(metadata_csv), str(labels_csv), ratios=SplitRatios(0.8, 0.1, 0.1), seed=42)
    print("Sample counts per split:", counts)

    verify_no_leakage(str(metadata_csv))
    print("No leakage detected: every unit_id is contained within a single split.")
