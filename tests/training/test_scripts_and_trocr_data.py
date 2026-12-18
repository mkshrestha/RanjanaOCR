"""Tests for dataset scripts, TrOCR preprocessing/slicing, and optional PyTorch CRNN smoke check."""

from __future__ import annotations

import csv

import numpy as np
import pytest
from PIL import Image, ImageDraw

from models.trocr.dataset import (
    filter_by_unit_type,
    load_label_rows,
    load_split_rows,
    stratified_holdout,
)
from models.trocr.preprocessing import PreprocessConfig, preprocess_image
from scripts.augmentation import AugmentationConfig, generate_augmentations
from scripts.metadata_manager import MetadataManager
from scripts.split_dataset import SplitRatios, split_dataset, verify_no_leakage
from scripts.transliteration import devanagari_to_iast, validate_iast
from scripts.validator import DatasetValidator


def test_transliteration_and_augmentation():
    iast = devanagari_to_iast("कृष्ण")
    assert iast == "kṛṣṇa"
    assert validate_iast(iast)

    canvas = np.full((64, 64, 3), 255, dtype=np.uint8)
    canvas[16:48, 16:48] = 0
    results = generate_augmentations(canvas, config=AugmentationConfig(seed=42))
    assert len(results) == 4
    assert all(r.image.shape[:2] == (64, 64) for r in results)


def test_trocr_preprocessing_and_csv_loading(tmp_path):
    img = Image.new("RGB", (40, 80), "white")
    ImageDraw.Draw(img).rectangle((10, 20, 30, 60), fill="black")
    out = preprocess_image(img, PreprocessConfig(resize_to=128))
    assert out.mode == "RGB"
    assert out.size == (128, 128)

    labels_csv = tmp_path / "labels.csv"
    with labels_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "label"])
        for i in range(6):
            writer.writerow([f"datasets/raw/images/characters/C000001_a/img_{i}.png", "a"])
        for i in range(6):
            writer.writerow([f"datasets/raw/images/words/W000001_ka/img_{i}.png", "ka"])

    rows = load_label_rows(labels_csv)
    assert len(rows) == 12
    chars = filter_by_unit_type(rows, ("character",))
    assert len(chars) == 6
    train, val = stratified_holdout(chars, holdout_per_class=1, seed=42)
    assert len(train) == 5 and len(val) == 1

    manifest = tmp_path / "shared_splits.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_path", "label", "group_key", "split"])
        writer.writeheader()
        writer.writerow({"image_path": "datasets/raw/images/words/W000001_ka/img_0.png", "label": "ka", "group_key": "W1:F1", "split": "train"})
        writer.writerow({"image_path": "datasets/raw/images/words/W000001_ka/img_1.png", "label": "ka", "group_key": "W2:F1", "split": "test"})
    assert len(load_split_rows(manifest, "train")) == 1
    assert len(load_split_rows(manifest, "test")) == 1


def test_metadata_split_and_validator(tmp_path):
    vocab_csv = tmp_path / "datasets" / "vocabulary" / "words.csv"
    vocab_csv.parent.mkdir(parents=True)
    with vocab_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["word_id", "source_text", "label", "unit_type"])
        for idx in range(1, 6):
            writer.writerow([f"W{idx:06d}", "कृष्ण", "kṛṣṇa", "word"])

    char_vocab_csv = tmp_path / "datasets" / "vocabulary" / "characters.csv"
    with char_vocab_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["word_id", "source_text", "label", "unit_type"])
        writer.writerow(["C000001", "क", "ka", "character"])

    font_file = tmp_path / "fonts" / "Dummy.ttf"
    font_file.parent.mkdir(parents=True)
    font_file.write_bytes(b"dummy")
    fonts_csv = tmp_path / "fonts" / "fonts.csv"
    fonts_csv.write_text("font_id,font_name,font_path\nF001,Dummy,fonts/Dummy.ttf\n", encoding="utf-8")

    meta_csv = tmp_path / "datasets" / "metadata" / "metadata.csv"
    labels_csv = tmp_path / "datasets" / "annotations" / "labels.csv"
    mgr = MetadataManager(str(meta_csv), str(labels_csv))

    char_img = "datasets/raw/images/characters/C000001_ka/C000001_F001_ORIGINAL.png"
    char_arch = "datasets/raw/images/originals/characters/C000001_ka/C000001_F001_ORIGINAL.png"
    for p in (tmp_path / char_img, tmp_path / char_arch):
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), "white").save(p)
    mgr.add_sample(
        unit_id="C000001",
        image_name="C000001_F001_ORIGINAL.png",
        image_path=char_img,
        original_archive_path=char_arch,
        source_text="क",
        iast_text="ka",
        font_id="F001",
        font_name="Dummy",
        font_path="fonts/Dummy.ttf",
        font_size=64,
        unit_type="character",
        image_width=32,
        image_height=32,
        augmentation_type="original",
    )

    for idx in range(1, 6):
        uid = f"W{idx:06d}"
        rel_img = f"datasets/raw/images/words/{uid}_kṛṣṇa/{uid}_F001_ORIGINAL.png"
        rel_arch = f"datasets/raw/images/originals/words/{uid}_kṛṣṇa/{uid}_F001_ORIGINAL.png"
        for p in (tmp_path / rel_img, tmp_path / rel_arch):
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32), "white").save(p)
        mgr.add_sample(
            unit_id=uid,
            image_name=f"{uid}_F001_ORIGINAL.png",
            image_path=rel_img,
            original_archive_path=rel_arch,
            source_text="कृष्ण",
            iast_text="kṛṣṇa",
            font_id="F001",
            font_name="Dummy",
            font_path="fonts/Dummy.ttf",
            font_size=64,
            unit_type="word",
            image_width=32,
            image_height=32,
            augmentation_type="original",
        )
    mgr.save()
    mgr.generate_labels()

    counts = split_dataset(str(meta_csv), str(labels_csv), SplitRatios(0.6, 0.2, 0.2), seed=42)
    assert sum(counts.values()) == 6
    assert verify_no_leakage(str(meta_csv))

    validator = DatasetValidator(str(tmp_path))
    report = validator.validate()
    assert not report.errors, report.render_text()


def test_crnn_split_keeps_characters_in_training_and_splits_words(tmp_path):
    pytest.importorskip("torch")
    from collections import Counter, defaultdict

    from models.crnn.data import create_group_splits, load_samples, load_split_manifest

    labels_csv = tmp_path / "labels.csv"
    metadata_csv = tmp_path / "metadata.csv"
    with labels_csv.open("w", encoding="utf-8", newline="") as labels_handle:
        labels_writer = csv.writer(labels_handle)
        labels_writer.writerow(["image_path", "label"])
        with metadata_csv.open("w", encoding="utf-8", newline="") as metadata_handle:
            metadata_writer = csv.DictWriter(
                metadata_handle, fieldnames=["image_path", "unit_id", "font_id", "sample_id", "source_text"]
            )
            metadata_writer.writeheader()
            for unit_type, prefix in (("words", "W"), ("characters", "C")):
                for unit_index in range(50):
                    unit_id = f"{prefix}{unit_index + 1:06d}"
                    source_text = f"shared{unit_index}" if unit_index < 10 else unit_id
                    for font_id in ("F001", "F002"):
                        for variant in range(5):
                            image_path = (
                                f"datasets/raw/images/{unit_type}/{unit_id}_unit/"
                                f"{unit_id}_{font_id}_variant_{variant}.png"
                            )
                            labels_writer.writerow([image_path, f"{prefix.lower()}{unit_index:02d}"])
                            metadata_writer.writerow(
                                {
                                    "image_path": image_path,
                                    "unit_id": unit_id,
                                    "font_id": font_id,
                                    "source_text": source_text,
                                    "sample_id": f"{unit_id}_{font_id}_{variant}",
                                }
                            )

    samples = load_samples(labels_csv, metadata_csv)
    assert len({sample.group_key for sample in samples}) == 100
    samples_without_metadata = load_samples(labels_csv)
    assert {sample.group_key for sample in samples_without_metadata} == {
        sample.group_key for sample in samples
    }
    manifest = tmp_path / "shared_splits.csv"
    assignments = create_group_splits(samples, manifest, seed=42)
    assert load_split_manifest(manifest, samples) == assignments
    assert Counter(assignments.values()) == {"train": 900, "validation": 50, "test": 50}
    assert Counter(
        assignments[sample.image_path] for sample in samples if sample.group_key.startswith("unit:W")
    ) == {"train": 400, "validation": 50, "test": 50}

    unit_splits = defaultdict(set)
    for sample in samples:
        unit_splits[sample.group_key].add(assignments[sample.image_path])
    assert all(len(splits) == 1 for splits in unit_splits.values())
    source_splits = defaultdict(set)
    for sample in samples:
        source_splits[sample.source_text].add(assignments[sample.image_path])
    assert all(len(splits) == 1 for splits in source_splits.values())
    assert all(
        assignments[sample.image_path] == "train"
        for sample in samples if sample.group_key.startswith("unit:C")
    )

    word_stage = create_group_splits(samples, None, seed=42, ratios=(0.9, 0.1, 0.0))
    assert Counter(
        word_stage[sample.image_path] for sample in samples if sample.group_key.startswith("unit:W")
    ) == {"train": 450, "validation": 50}
    assert all(
        word_stage[sample.image_path] == "train"
        for sample in samples if sample.source_text.startswith("shared")
    )

    content = manifest.read_text(encoding="utf-8")
    character = next(sample for sample in samples if sample.group_key.startswith("unit:C"))
    row = f"{character.image_path},{character.label},{character.group_key},"
    manifest.write_text(content.replace(row + "train", row + "test"), encoding="utf-8")
    with pytest.raises(ValueError, match="Character samples must be in training"):
        load_split_manifest(manifest, samples)


def test_crnn_smoke_if_torch_available():
    pytest.importorskip("torch")
    from models.crnn.smoke_test import main as crnn_smoke_main

    crnn_smoke_main()
