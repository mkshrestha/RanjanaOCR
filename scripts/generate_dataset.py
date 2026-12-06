"""
generate_dataset.py

The orchestrator. Coordinates every other module into the full pipeline
described in spec sections 9, 16, 21, 22:

    vocabulary (words.csv)
        -> transliteration (Devanagari -> IAST)
        -> font loading
        -> rendering (original PNG per font)
        -> augmentation (configured variants per font)
        -> image saving
        -> metadata generation (metadata.csv)
        -> label generation (labels.csv)
        -> validation

This is the only module that should be imported by the PySide6 GUI
(app/main_window.py) -- the GUI is a thin layer that calls generate_dataset()
with a GenerationConfig built from user input and displays progress/results.
It should never reimplement any generation logic itself (spec section 8/20).

Incremental/idempotent by construction: for every (unit_id, font_id,
augmentation_type) combination, MetadataManager.sample_exists() is checked
before any rendering/augmentation work happens, so re-running this script
on an unchanged vocabulary does no redundant work and creates no
duplicates (spec section 16).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

try:
    from transliteration import devanagari_to_iast, validate_iast, TransliterationError
    from renderer import RanjanaRenderer, RenderConfig, RenderError
    from augmentation import (
        generate_augmentations,
        load_image,
        save_image,
        augmentation_index,
        AugmentationConfig,
        AugmentationError,
        DEFAULT_AUGMENTATION_TYPES,
    )
    from metadata_manager import MetadataManager, MetadataError
    from validator import DatasetValidator
except ImportError:
    from .transliteration import devanagari_to_iast, validate_iast, TransliterationError
    from .renderer import RanjanaRenderer, RenderConfig, RenderError
    from .augmentation import (
        generate_augmentations,
        load_image,
        save_image,
        augmentation_index,
        AugmentationConfig,
        AugmentationError,
        DEFAULT_AUGMENTATION_TYPES,
    )
    from .metadata_manager import MetadataManager, MetadataError
    from .validator import DatasetValidator


@dataclass
class GenerationConfig:
    project_root: str
    vocabulary_csv: str = "datasets/vocabulary/words.csv"
    fonts_csv: str = "fonts/fonts.csv"
    metadata_csv: str = "datasets/metadata/metadata.csv"
    labels_csv: str = "datasets/annotations/labels.csv"
    characters_dir: str = "datasets/raw/images/characters"
    words_dir: str = "datasets/raw/images/words"
    originals_characters_dir: str = "datasets/raw/images/originals/characters"
    originals_words_dir: str = "datasets/raw/images/originals/words"

    # rendering
    font_size_px: int = 64
    padding: int = 20
    background_color: str = "white"
    foreground_color: str = "black"
    min_width: int = 0
    min_height: int = 0

    # augmentation
    augmentation_types: list[str] = field(default_factory=lambda: list(DEFAULT_AUGMENTATION_TYPES))
    seed: int = 42

    # which font_ids to use; None = every font in fonts.csv
    font_ids: list[str] | None = None

    # which unit_type rows from the vocabulary to process; None = all
    # (spec section 8: "choose character or word processing")
    unit_types: list[str] | None = None

    run_validation: bool = True


@dataclass
class GenerationSummary:
    units_processed: int = 0
    units_skipped_transliteration_error: int = 0
    images_rendered: int = 0
    images_augmented: int = 0
    images_skipped_existing: int = 0
    errors: list[str] = field(default_factory=list)


def _image_dir_for_unit_type(config: GenerationConfig, unit_type: str) -> str:
    return config.characters_dir if unit_type == "character" else config.words_dir


def _originals_dir_for_unit_type(config: GenerationConfig, unit_type: str) -> str:
    return config.originals_characters_dir if unit_type == "character" else config.originals_words_dir


def _unit_folder_name(unit_id: str, iast_text: str) -> str:
    """<unit_id>_<iast_label>, e.g. W000001_kṛṣṇa -- machine- and human-readable."""
    return f"{unit_id}_{iast_text}"


VOCAB_FIELDS = ["word_id", "source_text", "label", "unit_type"]


def _load_and_normalize_vocabulary(vocab_path: Path) -> list[dict]:
    """
    Read words.csv and guarantee every row has a valid `label` (IAST)
    column, auto-generating it from source_text where missing or
    structurally invalid, and persisting the result back to the file so
    it is never left to be manually typed (spec: "label must be
    generated automatically and should never need to be manually typed").

    Also transparently upgrades the older word_id,source_text,unit_type
    schema (no label column) to the new schema by adding the column.
    """
    with open(vocab_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    modified = False
    for row in rows:
        existing_label = (row.get("label") or "").strip()
        needs_generation = not existing_label or not validate_iast(existing_label)
        if needs_generation:
            try:
                row["label"] = devanagari_to_iast(row["source_text"])
            except TransliterationError:
                row["label"] = ""  # left blank; caller will skip this unit and report the error
            modified = True
        else:
            row["label"] = existing_label

    if modified:
        with open(vocab_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=VOCAB_FIELDS)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in VOCAB_FIELDS})

    return rows


def _stable_seed(base_seed: int, *parts: str) -> int:
    """
    Deterministic per-sample seed derived from base_seed + identifying
    parts. Using hashlib (not Python's built-in hash()) so this is stable
    across process restarts -- required for augmentations to reproduce
    identical parameters on re-runs of an already-generated sample.
    """
    key = f"{base_seed}:" + ":".join(parts)
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def generate_dataset(config: GenerationConfig, progress_callback=None) -> GenerationSummary:
    """
    Run the full pipeline. progress_callback, if given, is called as
    progress_callback(current_unit_index, total_units, unit_id) so a GUI
    can show a progress bar without this module knowing about Qt widgets.
    """
    root = Path(config.project_root)
    summary = GenerationSummary()

    vocab_path = root / config.vocabulary_csv
    if not vocab_path.exists():
        raise FileNotFoundError(f"Vocabulary file not found: {vocab_path}")

    vocab_rows = _load_and_normalize_vocabulary(vocab_path)

    # --- load fonts -------------------------------------------------------
    renderer = RanjanaRenderer()
    all_fonts = renderer.load_fonts_from_registry(str(root / config.fonts_csv))
    if config.font_ids:
        font_ids = [fid for fid in config.font_ids if fid in all_fonts]
    else:
        font_ids = list(all_fonts.keys())
    if not font_ids:
        raise RenderError("No fonts available to render with")

    render_cfg = RenderConfig(
        font_size_px=config.font_size_px,
        padding=config.padding,
        background_color=config.background_color,
        foreground_color=config.foreground_color,
        min_width=config.min_width,
        min_height=config.min_height,
    )

    # --- metadata manager (loads existing metadata for idempotency) ------
    mgr = MetadataManager(str(root / config.metadata_csv), str(root / config.labels_csv))

    # ensure output dirs exist (spec: system should auto-create missing dirs)
    for d in (
        config.characters_dir, config.words_dir,
        config.originals_characters_dir, config.originals_words_dir,
    ):
        (root / d).mkdir(parents=True, exist_ok=True)

    total = len(vocab_rows)
    for idx, row in enumerate(vocab_rows, start=1):
        unit_id = row["word_id"]
        source_text = row["source_text"]
        unit_type = row["unit_type"]
        iast_text = (row.get("label") or "").strip()

        if config.unit_types is not None and unit_type not in config.unit_types:
            continue

        if progress_callback:
            progress_callback(idx, total, unit_id)

        if not iast_text:
            summary.units_skipped_transliteration_error += 1
            summary.errors.append(f"{unit_id}: no valid label/IAST available for {source_text!r}")
            continue

        image_base_dir = _image_dir_for_unit_type(config, unit_type)
        originals_base_dir = _originals_dir_for_unit_type(config, unit_type)
        unit_folder = _unit_folder_name(unit_id, iast_text)
        unit_dir = root / image_base_dir / unit_folder
        originals_unit_dir = root / originals_base_dir / unit_folder

        for font_id in font_ids:
            font = all_fonts[font_id]

            # --- original render -----------------------------------------
            if mgr.sample_exists(unit_id, font_id, "original"):
                original_sample_id = mgr.get_sample_id(unit_id, font_id, "original")
                existing_row = next(
                    r for r in mgr.rows
                    if r.sample_id == original_sample_id
                )
                original_image_path = root / existing_row.image_path
                summary.images_skipped_existing += 1
            else:
                image_name = f"{unit_id}_{font_id}_ORIGINAL.png"
                original_image_path = unit_dir / image_name
                try:
                    w, h = renderer.render_to_file(
                        source_text, font_id, str(original_image_path), render_cfg
                    )
                except RenderError as exc:
                    summary.errors.append(f"{unit_id}/{font_id}: render failed: {exc}")
                    continue

                # Copy (not move) the clean original into the separate
                # originals archive, untouched by any augmentation.
                originals_unit_dir.mkdir(parents=True, exist_ok=True)
                archive_path = originals_unit_dir / image_name
                try:
                    shutil.copy2(original_image_path, archive_path)
                except OSError as exc:
                    summary.errors.append(
                        f"{unit_id}/{font_id}: failed to copy original into archive: {exc}"
                    )
                    continue

                original_sample_id = mgr.add_sample(
                    unit_id=unit_id,
                    image_name=image_name,
                    image_path=str(original_image_path.relative_to(root).as_posix()),
                    original_archive_path=str(archive_path.relative_to(root).as_posix()),
                    source_text=source_text,
                    iast_text=iast_text,
                    font_id=font_id,
                    font_name=font.font_name,
                    font_path=font.font_path,
                    font_size=config.font_size_px,
                    unit_type=unit_type,
                    image_width=w,
                    image_height=h,
                    augmentation_type="original",
                )
                summary.images_rendered += 1

            # --- augmentations ---------------------------------------------
            missing_types = [
                t for t in config.augmentation_types
                if not mgr.sample_exists(unit_id, font_id, t)
            ]
            if not missing_types:
                summary.images_skipped_existing += len(config.augmentation_types)
                continue

            try:
                original_img = load_image(str(original_image_path))
            except AugmentationError as exc:
                summary.errors.append(
                    f"{unit_id}/{font_id}: could not load original for augmentation: {exc}"
                )
                continue

            aug_seed = _stable_seed(config.seed, unit_id, font_id)
            aug_cfg = AugmentationConfig(seed=aug_seed)

            try:
                results = generate_augmentations(original_img, missing_types, aug_cfg)
            except AugmentationError as exc:
                summary.errors.append(f"{unit_id}/{font_id}: augmentation failed: {exc}")
                continue

            for result in results:
                aug_num = augmentation_index(result.augmentation_type)
                image_name = f"{unit_id}_{font_id}_AUG_{aug_num:03d}.png"
                image_path = unit_dir / image_name
                try:
                    save_image(result.image, str(image_path))
                except AugmentationError as exc:
                    summary.errors.append(f"{unit_id}/{font_id}/{result.augmentation_type}: save failed: {exc}")
                    continue

                h, w = result.image.shape[:2]
                mgr.add_sample(
                    unit_id=unit_id,
                    image_name=image_name,
                    image_path=str(image_path.relative_to(root).as_posix()),
                    source_text=source_text,
                    iast_text=iast_text,
                    font_id=font_id,
                    font_name=font.font_name,
                    font_path=font.font_path,
                    font_size=config.font_size_px,
                    unit_type=unit_type,
                    image_width=w,
                    image_height=h,
                    augmentation_type=result.augmentation_type,
                    augmentation_parameters=result.parameters,
                    parent_sample_id=original_sample_id,
                )
                summary.images_augmented += 1

        summary.units_processed += 1

    mgr.save()
    mgr.generate_labels()

    if config.run_validation:
        validator = DatasetValidator(
            str(root),
            metadata_csv=config.metadata_csv,
            labels_csv=config.labels_csv,
            vocabulary_csv=config.vocabulary_csv,
            fonts_csv=config.fonts_csv,
            image_dirs=(
                config.characters_dir, config.words_dir,
                config.originals_characters_dir, config.originals_words_dir,
            ),
        )
        report = validator.validate()
        summary.errors.extend(
            f"[validation] {i.category}: {i.message} (sample_id={i.sample_id})"
            for i in report.errors
        )

    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate the Ranjana OCR synthetic dataset")
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--vocabulary-csv", default="datasets/vocabulary/words.csv")
    parser.add_argument("--fonts-csv", default="fonts/fonts.csv")
    parser.add_argument("--font-size", type=int, default=64)
    parser.add_argument("--padding", type=int, default=20)
    parser.add_argument("--background-color", default="white")
    parser.add_argument("--foreground-color", default="black")
    parser.add_argument(
        "--augmentation-types",
        nargs="*",
        default=list(DEFAULT_AUGMENTATION_TYPES),
        help="e.g. --augmentation-types rotation blur noise scale",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--font-ids", nargs="*", default=None)
    parser.add_argument("--no-validate", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    config = GenerationConfig(
        project_root=args.project_root,
        vocabulary_csv=args.vocabulary_csv,
        fonts_csv=args.fonts_csv,
        font_size_px=args.font_size,
        padding=args.padding,
        background_color=args.background_color,
        foreground_color=args.foreground_color,
        augmentation_types=args.augmentation_types,
        seed=args.seed,
        font_ids=args.font_ids,
        run_validation=not args.no_validate,
    )

    def progress(current, total, unit_id):
        print(f"[{current}/{total}] processing {unit_id}...", file=sys.stderr)

    summary = generate_dataset(config, progress_callback=progress)

    print()
    print("Generation summary")
    print("-------------------")
    print(f"Units processed:              {summary.units_processed}")
    print(f"Units skipped (translit err): {summary.units_skipped_transliteration_error}")
    print(f"Images rendered (original):   {summary.images_rendered}")
    print(f"Images augmented:             {summary.images_augmented}")
    print(f"Images/steps skipped (exist): {summary.images_skipped_existing}")
    print(f"Errors:                       {len(summary.errors)}")
    for err in summary.errors:
        print(f"  - {err}")

    return 1 if summary.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
