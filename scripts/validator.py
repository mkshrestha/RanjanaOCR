"""
validator.py

Responsible for exactly one thing in the pipeline: dataset integrity.

It reads metadata.csv (the source of truth), labels.csv, words.csv
(vocabulary), fonts.csv (font registry), and the actual image files on
disk, and cross-checks all of them against each other. It does not
generate, render, or modify anything -- purely read-only validation.

Checks implemented (spec section 19):
    - every metadata image path exists on disk
    - every image is readable (not corrupt, has non-zero dimensions)
    - every sample_id is unique
    - every unit_id referenced in metadata exists in the vocabulary
    - every row has non-empty source_text / iast_text
    - every font_id referenced in metadata exists in fonts.csv and the
      font file itself exists
    - every image's recorded width/height matches its actual file
    - no duplicate metadata rows (same unit_id+font_id+augmentation_type
      appearing more than once)
    - no orphaned images (an image file on disk with no metadata row)
    - all IAST strings are structurally valid Unicode (via
      transliteration.validate_iast)
    - unit_type is one of the recognized/extensible values
    - augmentation_type is a recognized value ("original" or one of
      augmentation.AUGMENTATION_REGISTRY)
    - metadata.csv and labels.csv agree (same image_path -> label pairs)
    - every non-original row's parent_sample_id refers to a real,
      existing sample_id
    - every image on disk is traceable to a metadata row (same check as
      orphaned images, reported from the image side)
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.image import load_cv2_image  # noqa: E402
from utils.paths import resolve_image_path  # noqa: E402

try:
    from transliteration import validate_iast
except ImportError:  # allow running as part of a package
    from .transliteration import validate_iast  # type: ignore

try:
    from augmentation import AUGMENTATION_REGISTRY
except ImportError:
    from .augmentation import AUGMENTATION_REGISTRY  # type: ignore


RECOGNIZED_UNIT_TYPES = {"character", "word", "syllable", "phrase", "sentence"}
RECOGNIZED_AUGMENTATION_TYPES = {"original", *AUGMENTATION_REGISTRY.keys()}


@dataclass
class ValidationIssue:
    severity: str  # "error" | "warning"
    category: str
    message: str
    sample_id: str = ""


@dataclass
class ValidationReport:
    total_samples: int = 0
    valid_samples: int = 0
    issues: list[ValidationIssue] = field(default_factory=list)

    def add(self, severity: str, category: str, message: str, sample_id: str = "") -> None:
        self.issues.append(ValidationIssue(severity, category, message, sample_id))

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    def error_sample_ids(self) -> set[str]:
        return {i.sample_id for i in self.errors if i.sample_id}

    def render_text(self) -> str:
        invalid_count = len(self.error_sample_ids())
        lines = [
            "Dataset Validation Report",
            "",
            f"Total samples: {self.total_samples}",
            f"Valid samples: {self.total_samples - invalid_count}",
            f"Errors: {len(self.errors)}",
            f"Warnings: {len(self.warnings)}",
        ]
        if self.issues:
            lines.append("")
            lines.append("Details:")
            for issue in self.issues:
                prefix = f"[{issue.severity.upper()}] {issue.category}"
                sid = f" (sample_id={issue.sample_id})" if issue.sample_id else ""
                lines.append(f"  {prefix}: {issue.message}{sid}")
        return "\n".join(lines)


class DatasetValidator:
    def __init__(
        self,
        project_root: str,
        metadata_csv: str = "datasets/metadata/metadata.csv",
        labels_csv: str = "datasets/annotations/labels.csv",
        vocabulary_csv: str = "datasets/vocabulary/words.csv",
        characters_vocabulary_csv: str | None = "datasets/vocabulary/characters.csv",
        fonts_csv: str = "fonts/fonts.csv",
        image_dirs: tuple[str, ...] = (
            "datasets/raw/images/characters",
            "datasets/raw/images/words",
            "datasets/raw/images/originals/characters",
            "datasets/raw/images/originals/words",
        ),
    ):
        self.root = Path(project_root)
        self.metadata_csv = self.root / metadata_csv
        self.labels_csv = self.root / labels_csv
        self.vocabulary_csv = self.root / vocabulary_csv
        self.characters_vocabulary_csv = (
            self.root / characters_vocabulary_csv if characters_vocabulary_csv else None
        )
        self.fonts_csv = self.root / fonts_csv
        self.image_dirs = [self.root / d for d in image_dirs]

    # ------------------------------------------------------------------
    # Loaders
    # ------------------------------------------------------------------

    def _load_csv(self, path: Path) -> list[dict]:
        if not path.exists():
            return []
        with open(path, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def _load_image_dims(self, path: Path) -> tuple[int, int] | None:
        """Load image dimensions in a Unicode-safe way on Windows."""
        try:
            import cv2

            img = load_cv2_image(path, flags=cv2.IMREAD_UNCHANGED)
            if img is None:
                return None
            h, w = img.shape[:2]
            return w, h
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def validate(self) -> ValidationReport:
        report = ValidationReport()

        metadata_rows = self._load_csv(self.metadata_csv)
        labels_rows = self._load_csv(self.labels_csv)
        vocab_rows = self._load_csv(self.vocabulary_csv)
        if self.characters_vocabulary_csv and self.characters_vocabulary_csv.exists():
            vocab_rows = vocab_rows + self._load_csv(self.characters_vocabulary_csv)
        font_rows = self._load_csv(self.fonts_csv)

        report.total_samples = len(metadata_rows)

        valid_unit_ids = {r["word_id"] for r in vocab_rows}
        valid_font_ids = {r["font_id"] for r in font_rows}
        font_paths = {r["font_id"]: r["font_path"] for r in font_rows}

        sample_id_counter: Counter = Counter()
        dedup_key_counter: Counter = Counter()
        known_sample_ids: set[str] = set()
        images_referenced: set[Path] = set()

        for row in metadata_rows:
            sid = row.get("sample_id", "")
            sample_id_counter[sid] += 1
            known_sample_ids.add(sid)
            dedup_key_counter[
                (row.get("unit_id"), row.get("font_id"), row.get("augmentation_type"))
            ] += 1

        # --- per-row checks -------------------------------------------------
        for row in metadata_rows:
            sid = row.get("sample_id", "")

            # unique sample_id
            if sample_id_counter[sid] > 1:
                report.add("error", "duplicate_sample_id",
                           f"sample_id appears {sample_id_counter[sid]} times", sid)

            # duplicate (unit_id, font_id, augmentation_type) combination
            key = (row.get("unit_id"), row.get("font_id"), row.get("augmentation_type"))
            if dedup_key_counter[key] > 1:
                report.add("error", "duplicate_metadata_row",
                           f"duplicate combination unit_id={key[0]} font_id={key[1]} "
                           f"augmentation_type={key[2]}", sid)

            # unit_id validity
            if valid_unit_ids and row.get("unit_id") not in valid_unit_ids:
                report.add("error", "invalid_unit_id",
                           f"unit_id {row.get('unit_id')!r} not found in vocabulary", sid)

            # source_text / iast_text presence
            if not row.get("source_text", "").strip():
                report.add("error", "missing_source_text", "source_text is empty", sid)
            if not row.get("iast_text", "").strip():
                report.add("error", "missing_iast_text", "iast_text is empty", sid)
            elif not validate_iast(row["iast_text"]):
                report.add("error", "invalid_iast_text",
                           f"iast_text {row['iast_text']!r} failed structural validation", sid)

            # font validity
            font_id = row.get("font_id", "")
            if valid_font_ids and font_id not in valid_font_ids:
                report.add("error", "invalid_font_id",
                           f"font_id {font_id!r} not found in fonts.csv", sid)
            else:
                font_path = font_paths.get(font_id, row.get("font_path", ""))
                if font_path and not (self.root / font_path).exists():
                    report.add("error", "missing_font_file",
                               f"font file not found: {font_path}", sid)

            # unit_type validity
            if row.get("unit_type") not in RECOGNIZED_UNIT_TYPES:
                report.add("error", "invalid_unit_type",
                           f"unit_type {row.get('unit_type')!r} not recognized", sid)

            # augmentation_type validity
            if row.get("augmentation_type") not in RECOGNIZED_AUGMENTATION_TYPES:
                report.add("error", "invalid_augmentation_type",
                           f"augmentation_type {row.get('augmentation_type')!r} not recognized", sid)

            # parent_sample_id validity
            parent_id = row.get("parent_sample_id", "")
            if row.get("augmentation_type") != "original":
                if not parent_id:
                    report.add("error", "missing_parent_id",
                               "augmented sample has no parent_sample_id", sid)
                elif parent_id not in known_sample_ids:
                    report.add("error", "invalid_parent_id",
                               f"parent_sample_id {parent_id!r} does not exist", sid)

            # image existence, readability, dimensions
            image_path = row.get("image_path", "")
            if not image_path:
                report.add("error", "missing_image_path", "image_path is empty", sid)
                continue

            abs_path = resolve_image_path(image_path, self.root)
            images_referenced.add(abs_path.resolve())

            if not abs_path.exists():
                report.add("error", "missing_image_file",
                           f"image file does not exist: {image_path}", sid)
                continue

            dims = self._load_image_dims(abs_path)
            if dims is None:
                report.add("error", "unreadable_image",
                           f"image file could not be read: {image_path}", sid)
                continue

            w, h = dims
            if w <= 0 or h <= 0:
                report.add("error", "invalid_dimensions",
                           f"image has invalid dimensions {w}x{h}", sid)

            # originals-archive copy: required for "original" rows, must
            # not exist for augmented rows (archive holds clean renders only)
            archive_path = row.get("original_archive_path", "")
            if row.get("augmentation_type") == "original":
                if not archive_path:
                    report.add("warning", "missing_archive_copy",
                               "original sample has no original_archive_path recorded", sid)
                else:
                    archive_abs = resolve_image_path(archive_path, self.root)
                    images_referenced.add(archive_abs.resolve())
                    if not archive_abs.exists():
                        report.add("error", "missing_archive_file",
                                   f"originals-archive copy does not exist: {archive_path}", sid)
            elif archive_path:
                report.add("warning", "unexpected_archive_path",
                           f"non-original sample should not have an archive copy: {archive_path}", sid)

            try:
                recorded_w = int(row.get("image_width", 0))
                recorded_h = int(row.get("image_height", 0))
                if recorded_w != w or recorded_h != h:
                    report.add("warning", "dimension_mismatch",
                               f"metadata says {recorded_w}x{recorded_h}, "
                               f"actual file is {w}x{h}", sid)
            except ValueError:
                report.add("error", "invalid_dimensions",
                           "image_width/image_height are not valid integers", sid)

        # --- orphaned images (on disk, no metadata row) ---------------------
        for image_dir in self.image_dirs:
            if not image_dir.exists():
                continue
            for img_file in image_dir.rglob("*.png"):
                if img_file.resolve() not in images_referenced:
                    report.add("warning", "orphaned_image",
                               f"image on disk has no metadata row: "
                               f"{img_file.relative_to(self.root)}")

        # --- metadata.csv vs labels.csv consistency --------------------------
        metadata_pairs = {
            (r["image_path"], r["iast_text"]) for r in metadata_rows if r.get("image_path")
        }
        label_pairs = {
            (r["image_path"], r["label"]) for r in labels_rows if r.get("image_path")
        }
        if metadata_pairs != label_pairs:
            missing_in_labels = metadata_pairs - label_pairs
            missing_in_metadata = label_pairs - metadata_pairs
            for image_path, _ in missing_in_labels:
                report.add("warning", "labels_out_of_sync",
                           f"row present in metadata.csv but missing from labels.csv: {image_path}")
            for image_path, _ in missing_in_metadata:
                report.add("warning", "labels_out_of_sync",
                           f"row present in labels.csv but not in metadata.csv: {image_path}")

        report.valid_samples = report.total_samples - len(report.error_sample_ids())
        return report


if __name__ == "__main__":
    # Quick manual smoke test: python scripts/validator.py
    project_root = Path(__file__).resolve().parent.parent
    validator = DatasetValidator(str(project_root))
    report = validator.validate()
    print(report.render_text())
    raise SystemExit(1 if report.errors else 0)
