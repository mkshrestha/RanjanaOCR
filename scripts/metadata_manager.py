"""
metadata_manager.py

Responsible for exactly one thing in the pipeline:

    Generated images  --->  metadata.csv (source of truth) + labels.csv (derived)

This module owns:
  - assigning stable sample_id values (S000001, S000002, ...)
  - tracking parent/child relationships between an original image and its
    augmented variants
  - detecting whether a given (unit_id, font_id, augmentation_type)
    combination has already been generated, so generate_dataset.py can
    skip it -- this is what makes the overall pipeline idempotent and
    incremental (spec sections 12, 14, 16)
  - writing/updating datasets/metadata/metadata.csv
  - deriving datasets/annotations/labels.csv from metadata.csv

metadata.csv is always the source of truth. labels.csv is regenerated
from it on demand and should never be hand-edited (spec section 15).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional


METADATA_FIELDS = [
    "sample_id",
    "unit_id",
    "image_name",
    "image_path",
    "original_archive_path",
    "source_text",
    "iast_text",
    "font_id",
    "font_name",
    "font_path",
    "font_size",
    "unit_type",
    "image_width",
    "image_height",
    "augmentation_type",
    "augmentation_parameters",
    "parent_sample_id",
    "split",
]


class MetadataError(Exception):
    """Raised on metadata consistency problems (bad sample id, missing parent, etc.)."""


@dataclass
class MetadataRow:
    sample_id: str
    unit_id: str
    image_name: str
    image_path: str
    source_text: str
    iast_text: str
    font_id: str
    font_name: str
    font_path: str
    font_size: int
    unit_type: str
    image_width: int
    image_height: int
    augmentation_type: str  # "original" for the unaugmented render
    original_archive_path: str = ""  # copy in datasets/raw/images/originals/... (original rows only)
    augmentation_parameters: str = ""  # serialized "key=val,key=val"
    parent_sample_id: str = ""
    split: str = ""

    def to_csv_row(self) -> dict:
        return {f: getattr(self, f) for f in METADATA_FIELDS}


def serialize_parameters(parameters: Optional[dict]) -> str:
    """Turn {'rotation_angle': 2.1} into 'rotation_angle=2.1', sorted for determinism."""
    if not parameters:
        return ""
    return ",".join(f"{k}={v}" for k, v in sorted(parameters.items()))


class MetadataManager:
    """
    Loads existing metadata.csv (if present), lets the caller add new
    sample rows (skipping ones that already exist), and writes
    metadata.csv / labels.csv back out.
    """

    def __init__(self, metadata_csv_path: str, labels_csv_path: str):
        self.metadata_csv_path = Path(metadata_csv_path)
        self.labels_csv_path = Path(labels_csv_path)

        self._rows: list[MetadataRow] = []
        # dedup index: (unit_id, font_id, augmentation_type) -> sample_id
        self._existing_keys: dict[tuple[str, str, str], str] = {}
        # sample_id -> row, for parent lookups / validation
        self._by_sample_id: dict[str, MetadataRow] = {}
        self._next_seq = 1

        self._load_existing()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load_existing(self) -> None:
        if not self.metadata_csv_path.exists():
            return

        with open(self.metadata_csv_path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for raw in reader:
                row = MetadataRow(
                    sample_id=raw["sample_id"],
                    unit_id=raw["unit_id"],
                    image_name=raw["image_name"],
                    image_path=raw["image_path"],
                    source_text=raw["source_text"],
                    iast_text=raw["iast_text"],
                    font_id=raw["font_id"],
                    font_name=raw["font_name"],
                    font_path=raw["font_path"],
                    font_size=int(raw["font_size"]) if raw["font_size"] else 0,
                    unit_type=raw["unit_type"],
                    image_width=int(raw["image_width"]) if raw["image_width"] else 0,
                    image_height=int(raw["image_height"]) if raw["image_height"] else 0,
                    augmentation_type=raw["augmentation_type"],
                    original_archive_path=raw.get("original_archive_path", ""),
                    augmentation_parameters=raw.get("augmentation_parameters", ""),
                    parent_sample_id=raw.get("parent_sample_id", ""),
                    split=raw.get("split", ""),
                )
                self._register_row(row)

    def _register_row(self, row: MetadataRow) -> None:
        self._rows.append(row)
        key = (row.unit_id, row.font_id, row.augmentation_type)
        self._existing_keys[key] = row.sample_id
        self._by_sample_id[row.sample_id] = row

        # keep next_seq ahead of every existing sample_id, regardless of
        # load order, so newly assigned IDs never collide
        try:
            seq = int(row.sample_id.lstrip("S"))
            self._next_seq = max(self._next_seq, seq + 1)
        except ValueError:
            pass  # tolerate unexpected sample_id formats rather than crash

    # ------------------------------------------------------------------
    # Sample ID assignment
    # ------------------------------------------------------------------

    def _new_sample_id(self) -> str:
        sample_id = f"S{self._next_seq:06d}"
        self._next_seq += 1
        return sample_id

    # ------------------------------------------------------------------
    # Dedup / idempotency
    # ------------------------------------------------------------------

    def sample_exists(self, unit_id: str, font_id: str, augmentation_type: str) -> bool:
        return (unit_id, font_id, augmentation_type) in self._existing_keys

    def get_sample_id(self, unit_id: str, font_id: str, augmentation_type: str) -> Optional[str]:
        return self._existing_keys.get((unit_id, font_id, augmentation_type))

    # ------------------------------------------------------------------
    # Adding rows
    # ------------------------------------------------------------------

    def add_sample(
        self,
        *,
        unit_id: str,
        image_name: str,
        image_path: str,
        source_text: str,
        iast_text: str,
        font_id: str,
        font_name: str,
        font_path: str,
        font_size: int,
        unit_type: str,
        image_width: int,
        image_height: int,
        augmentation_type: str = "original",
        original_archive_path: str = "",
        augmentation_parameters: Optional[dict] = None,
        parent_sample_id: str = "",
        split: str = "",
    ) -> str:
        """
        Register a generated sample. If this exact (unit_id, font_id,
        augmentation_type) combination already exists, no new row is
        added and the existing sample_id is returned unchanged -- this
        is what makes generation idempotent (spec section 16).

        For augmented variants, parent_sample_id must reference an
        already-registered sample_id (normally the "original" row for
        the same unit_id + font_id).
        """
        existing = self.get_sample_id(unit_id, font_id, augmentation_type)
        if existing is not None:
            return existing

        if parent_sample_id and parent_sample_id not in self._by_sample_id:
            raise MetadataError(
                f"parent_sample_id {parent_sample_id!r} does not exist; "
                "register the parent (original) sample before its augmentations"
            )

        sample_id = self._new_sample_id()
        row = MetadataRow(
            sample_id=sample_id,
            unit_id=unit_id,
            image_name=image_name,
            image_path=image_path,
            source_text=source_text,
            iast_text=iast_text,
            font_id=font_id,
            font_name=font_name,
            font_path=font_path,
            font_size=font_size,
            unit_type=unit_type,
            image_width=image_width,
            image_height=image_height,
            augmentation_type=augmentation_type,
            original_archive_path=original_archive_path,
            augmentation_parameters=serialize_parameters(augmentation_parameters),
            parent_sample_id=parent_sample_id,
            split=split,
        )
        self._register_row(row)
        return sample_id

    def set_split(self, unit_id: str, split: str) -> None:
        """Assign a split to every existing row for a given unit_id."""
        for row in self._rows:
            if row.unit_id == unit_id:
                row.split = split

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self) -> None:
        """Write all rows (existing + newly added) back to metadata.csv."""
        self.metadata_csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.metadata_csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=METADATA_FIELDS)
            writer.writeheader()
            for row in self._rows:
                writer.writerow(row.to_csv_row())

    def generate_labels(self) -> None:
        """Derive labels.csv (image_path,label) from the current metadata rows."""
        self.labels_csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.labels_csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image_path", "label"])
            for row in self._rows:
                writer.writerow([row.image_path, row.iast_text])

    # ------------------------------------------------------------------
    # Introspection (used by validator.py / split_dataset.py)
    # ------------------------------------------------------------------

    @property
    def rows(self) -> list[MetadataRow]:
        return list(self._rows)

    def row_count(self) -> int:
        return len(self._rows)


if __name__ == "__main__":
    # Quick manual smoke test: python scripts/metadata_manager.py
    # Simulates registering the samples rendered/augmented in the previous
    # two steps for W000001, run TWICE to prove idempotency.
    project_root = Path(__file__).resolve().parent.parent
    metadata_csv = project_root / "datasets" / "metadata" / "metadata.csv"
    labels_csv = project_root / "datasets" / "annotations" / "labels.csv"

    for attempt in (1, 2):
        mgr = MetadataManager(str(metadata_csv), str(labels_csv))
        before = mgr.row_count()

        original_id = mgr.add_sample(
            unit_id="W000001",
            image_name="W000001_F001_ORIGINAL.png",
            image_path="datasets/raw/images/words/W000001_F001_ORIGINAL.png",
            source_text="कृष्ण",
            iast_text="kṛṣṇa",
            font_id="F001",
            font_name="RanjanaFontA",
            font_path="fonts/RanjanaFontA.ttf",
            font_size=64,
            unit_type="word",
            image_width=185,
            image_height=144,
            augmentation_type="original",
        )

        mgr.add_sample(
            unit_id="W000001",
            image_name="W000001_F001_ROTATION.png",
            image_path="datasets/raw/images/words/W000001_F001_ROTATION.png",
            source_text="कृष्ण",
            iast_text="kṛṣṇa",
            font_id="F001",
            font_name="RanjanaFontA",
            font_path="fonts/RanjanaFontA.ttf",
            font_size=64,
            unit_type="word",
            image_width=185,
            image_height=144,
            augmentation_type="rotation",
            augmentation_parameters={"rotation_angle": 0.697},
            parent_sample_id=original_id,
        )

        after = mgr.row_count()
        mgr.save()
        mgr.generate_labels()
        print(f"attempt {attempt}: rows before={before} after={after} (should not grow on attempt 2)")
