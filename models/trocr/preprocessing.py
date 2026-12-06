"""
preprocessing.py

Image preprocessing pipeline applied to every Ranjana glyph/word image
before it reaches the TrOCR processor.

Pipeline (each step individually toggleable):
    1. Flatten transparency -> plain RGB on a white background
    2. Grayscale + ensure light background
    3. Deskew        (OFF by default -- reverses rotation augmentation)
    4. Binarize      (OFF by default -- erases sub-threshold noise augmentation)
    5. CLAHE         (ON by default -- local contrast normalization)
    6. Pad to square (aspect-preserving, avoids squashing tall/thin akṣaras)
    7. (optional) Resize to a fixed size for visualization/standalone use.
       During training leave resize_to=None so TrOCRProcessor handles the
       final resize + normalization for the chosen checkpoint.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.image import (  # noqa: E402
    apply_clahe as _apply_clahe,
    ensure_light_background as _ensure_light_background,
    flatten_to_rgb as _flatten_to_rgb,
)


@dataclass
class PreprocessConfig:
    do_deskew: bool = False
    do_binarize: bool = False
    do_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)
    do_pad_square: bool = True
    max_deskew_angle: float = 15.0  # degrees; larger measured angles are treated as noise and ignored
    pad_margin_frac: float = 0.08  # extra white margin added around the glyph after squaring
    resize_to: int | None = None  # None = leave final resize to TrOCRProcessor


def _deskew(gray: np.ndarray, max_angle: float) -> np.ndarray:
    """Estimate skew from ink-pixel bounding box and rotate to correct it."""
    _, ink_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(ink_mask > 0))
    if coords.shape[0] < 10:
        return gray

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    if abs(angle) > max_angle:
        return gray

    h, w = gray.shape
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        gray,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def _binarize(gray: np.ndarray) -> np.ndarray:
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def _clahe(gray: np.ndarray, clip_limit: float, tile_grid_size: tuple[int, int]) -> np.ndarray:
    return _apply_clahe(gray, clip_limit=clip_limit, tile_grid_size=tile_grid_size)


def _pad_to_square(gray: np.ndarray, margin_frac: float, bg: int = 255) -> np.ndarray:
    h, w = gray.shape
    margin = int(round(max(h, w) * margin_frac))
    size = max(h, w) + 2 * margin
    canvas = np.full((size, size), bg, dtype=gray.dtype)
    y_off = (size - h) // 2
    x_off = (size - w) // 2
    canvas[y_off : y_off + h, x_off : x_off + w] = gray
    return canvas


def preprocess_image(image: Image.Image, cfg: PreprocessConfig = PreprocessConfig()) -> Image.Image:
    """Run the full preprocessing pipeline on a single PIL image and return a PIL RGB image."""
    rgb = _flatten_to_rgb(image)
    gray = np.array(rgb.convert("L"))
    gray = _ensure_light_background(gray)

    if cfg.do_deskew:
        gray = _deskew(gray, cfg.max_deskew_angle)

    if cfg.do_binarize:
        gray = _binarize(gray)

    if cfg.do_clahe:
        gray = _clahe(gray, cfg.clahe_clip_limit, cfg.clahe_tile_grid_size)

    if cfg.do_pad_square:
        gray = _pad_to_square(gray, cfg.pad_margin_frac)

    out = Image.fromarray(gray).convert("RGB")
    if cfg.resize_to is not None:
        out = out.resize((cfg.resize_to, cfg.resize_to), Image.LANCZOS)
    return out


if __name__ == "__main__":
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else "preprocessed_preview.png"
    img = Image.open(src)
    result = preprocess_image(img, PreprocessConfig(resize_to=384))
    result.save(dst)
    print(f"Wrote {dst} ({result.size})")
