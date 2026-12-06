"""Portable path discovery and centralized dataset resolution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def get_project_root(anchor: Path | None = None) -> Path:
    """Resolve the repository root dynamically without hardcoded machine paths."""
    if anchor is not None:
        current = anchor.resolve()
        if current.is_file():
            current = current.parent
        for candidate in (current, *current.parents):
            if (candidate / "datasets").is_dir() and (candidate / "models").is_dir():
                return candidate
    return Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class DatasetPaths:
    """Canonical locations inside the centralized `datasets/` directory."""

    project_root: Path

    @property
    def datasets_dir(self) -> Path:
        return self.project_root / "datasets"

    @property
    def raw_dir(self) -> Path:
        return self.datasets_dir / "raw"

    @property
    def raw_images_dir(self) -> Path:
        return self.raw_dir / "images"

    @property
    def characters_dir(self) -> Path:
        return self.raw_images_dir / "characters"

    @property
    def words_dir(self) -> Path:
        return self.raw_images_dir / "words"

    @property
    def originals_characters_dir(self) -> Path:
        return self.raw_images_dir / "originals" / "characters"

    @property
    def originals_words_dir(self) -> Path:
        return self.raw_images_dir / "originals" / "words"

    @property
    def splits_dir(self) -> Path:
        return self.datasets_dir / "splits"

    @property
    def shared_splits_csv(self) -> Path:
        return self.splits_dir / "shared_splits.csv"

    @property
    def annotations_dir(self) -> Path:
        return self.datasets_dir / "annotations"

    @property
    def labels_csv(self) -> Path:
        return self.annotations_dir / "labels.csv"

    @property
    def metadata_dir(self) -> Path:
        return self.datasets_dir / "metadata"

    @property
    def metadata_csv(self) -> Path:
        return self.metadata_dir / "metadata.csv"

    @property
    def vocabulary_dir(self) -> Path:
        return self.datasets_dir / "vocabulary"

    @property
    def vocabulary_csv(self) -> Path:
        return self.vocabulary_dir / "words.csv"

    @property
    def characters_vocabulary_csv(self) -> Path:
        return self.vocabulary_dir / "characters.csv"

    @property
    def fonts_csv(self) -> Path:
        return self.project_root / "fonts" / "fonts.csv"


def get_dataset_paths(project_root: Path | None = None) -> DatasetPaths:
    root = Path(project_root).resolve() if project_root is not None else get_project_root()
    return DatasetPaths(project_root=root)


def resolve_project_path(
    path: str | Path | None,
    default_rel: str | Path,
    project_root: Path,
) -> Path:
    """Resolve `path` relative to `project_root`, falling back to `default_rel`."""
    candidate = Path(path) if path is not None else Path(default_rel)
    if candidate.is_absolute():
        return candidate
    return project_root / candidate


def resolve_image_path(image_path: str | Path, project_root: Path) -> Path:
    """Resolve an image path across the centralized `datasets/` layout.

    Supports:
    - Canonical paths under `datasets/raw/images/...`
    - Legacy paths recorded in existing CSVs (`data/images/...`)
    - Shorthand paths (`words/...`, `characters/...`, `images/...`, `raw/...`)

    Returns the first existing path on disk, or the canonical expected path under
    `datasets/raw/images/...` (or `project_root / image_path`) if not yet placed.
    """
    raw_path = Path(image_path)
    if raw_path.is_absolute():
        return raw_path

    normalized = str(image_path).replace("\\", "/").lstrip("/")
    root = Path(project_root)
    datasets_dir = root / "datasets"
    raw_dir = datasets_dir / "raw"
    raw_images_dir = raw_dir / "images"

    candidates: list[Path] = [root / normalized]

    if normalized.startswith("data/images/"):
        sub = normalized[len("data/images/"):]
        candidates.extend([raw_images_dir / sub, raw_dir / sub])
    elif normalized.startswith("data/"):
        sub = normalized[len("data/"):]
        candidates.extend([datasets_dir / sub, raw_dir / sub])
    elif normalized.startswith("images/"):
        sub = normalized[len("images/"):]
        candidates.extend([raw_images_dir / sub, raw_dir / sub])
    elif normalized.startswith("raw/"):
        sub = normalized[len("raw/"):]
        candidates.extend([raw_dir / sub, raw_images_dir / sub])
    else:
        candidates.extend([raw_images_dir / normalized, raw_dir / normalized, datasets_dir / normalized])

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    if normalized.startswith("data/images/"):
        return raw_images_dir / normalized[len("data/images/"):]
    return candidates[0]
