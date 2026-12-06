"""Shared image I/O and common OCR preprocessing primitives."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def flatten_to_rgb(image: Image.Image, bg: int = 255) -> Image.Image:
    """Composite any alpha/transparency channel onto a solid background, returning RGB."""
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (bg, bg, bg))
        background.paste(rgba, mask=rgba.split()[-1])
        return background
    return image.convert("RGB")


def ensure_light_background(gray: np.ndarray) -> np.ndarray:
    """Invert polarity if border pixels indicate light ink on a dark background."""
    if gray.size == 0:
        raise ValueError("Image has no pixels")
    border = np.concatenate((gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]))
    if float(border.mean()) < 128.0:
        return 255 - gray
    return gray


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization to a grayscale array."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def load_cv2_image(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Read an image via Python bytes + cv2.imdecode (Unicode-safe on Windows)."""
    p = Path(path)
    data = p.read_bytes()
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, flags)


def save_cv2_image(image: np.ndarray, path: str | Path, ext: str = ".png") -> None:
    """Write an image via cv2.imencode + Path.write_bytes (Unicode-safe on Windows)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(ext, image)
    if not success:
        raise RuntimeError(f"Failed to encode image as {ext} for {out_path}")
    out_path.write_bytes(encoded.tobytes())
