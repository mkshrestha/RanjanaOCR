"""Tests for portable paths, configs, Unicode text normalization, and shared image helpers."""

from __future__ import annotations

import numpy as np
from PIL import Image

from utils.config import load_json_config
from utils.image import (
    apply_clahe,
    ensure_light_background,
    flatten_to_rgb,
    load_cv2_image,
    save_cv2_image,
)
from utils.paths import get_dataset_paths, get_project_root, resolve_image_path
from utils.text import normalize_text


def test_project_root_and_dataset_paths():
    root = get_project_root()
    assert (root / "datasets").is_dir()
    assert (root / "models" / "crnn").is_dir()
    assert (root / "models" / "trocr").is_dir()
    assert (root / "configs").is_dir()

    ds = get_dataset_paths(root)
    assert ds.labels_csv == root / "datasets" / "annotations" / "labels.csv"
    assert ds.metadata_csv == root / "datasets" / "metadata" / "metadata.csv"
    assert ds.vocabulary_csv == root / "datasets" / "vocabulary" / "words.csv"
    assert ds.shared_splits_csv == root / "datasets" / "splits" / "shared_splits.csv"
    assert ds.raw_images_dir == root / "datasets" / "raw" / "images"


def test_resolve_image_path_supports_legacy_and_canonical_paths(tmp_path):
    img_dir = tmp_path / "datasets" / "raw" / "images" / "words" / "W000001_ūḍha"
    img_dir.mkdir(parents=True)
    target = img_dir / "W000001_F001_ORIGINAL.png"
    target.write_bytes(b"png")

    legacy_resolved = resolve_image_path(
        "data/images/words/W000001_ūḍha/W000001_F001_ORIGINAL.png", tmp_path
    )
    canonical_resolved = resolve_image_path(
        "datasets/raw/images/words/W000001_ūḍha/W000001_F001_ORIGINAL.png", tmp_path
    )
    shorthand_resolved = resolve_image_path(
        "words/W000001_ūḍha/W000001_F001_ORIGINAL.png", tmp_path
    )
    assert legacy_resolved == target
    assert canonical_resolved == target
    assert shorthand_resolved == target


def test_normalize_text_nfc_and_strip():
    decomposed = "k\u0323\u0073\u0323"
    nfd_sample = "a\u0304"  # a + combining macron
    assert normalize_text(f"  {nfd_sample}  ") == "ā"
    assert normalize_text(f" {decomposed} ", strip_edges=False).startswith(" ")


def test_shared_image_helpers_unicode_safe(tmp_path):
    rgba = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    rgb = flatten_to_rgb(rgba)
    assert rgb.mode == "RGB"
    assert rgb.getpixel((0, 0)) == (255, 255, 255)

    dark_bg = np.zeros((24, 24), dtype=np.uint8)
    dark_bg[8:16, 8:16] = 255
    inverted = ensure_light_background(dark_bg)
    assert inverted[0, 0] == 255
    assert inverted[12, 12] == 0

    clahe_out = apply_clahe(inverted)
    assert clahe_out.shape == (24, 24)

    unicode_path = tmp_path / "W000001_ūḍha" / "sample.png"
    bgr = np.full((16, 20, 3), 255, dtype=np.uint8)
    save_cv2_image(bgr, unicode_path)
    loaded = load_cv2_image(unicode_path)
    assert loaded is not None
    assert loaded.shape == (16, 20, 3)


def test_configs_are_valid_and_point_to_central_datasets():
    root = get_project_root()
    crnn_cfg = load_json_config(root / "configs" / "crnn.json")
    trocr_cfg = load_json_config(root / "configs" / "trocr.json")

    assert crnn_cfg["labels_csv"] == "datasets/annotations/labels.csv"
    assert crnn_cfg["metadata_csv"] == "datasets/metadata/metadata.csv"
    assert crnn_cfg["split_manifest"] == "datasets/splits/shared_splits.csv"
    assert abs(crnn_cfg["train_ratio"] + crnn_cfg["validation_ratio"] + crnn_cfg["test_ratio"] - 1.0) < 1e-8

    assert trocr_cfg["labels_csv"] == "datasets/annotations/labels.csv"
    assert trocr_cfg["pretrained"] == "microsoft/trocr-base-printed"
    assert "preprocessing" in trocr_cfg
