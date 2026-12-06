"""
augmentation.py

Responsible for exactly one thing in the pipeline:

    Original rendered PNG  --->  Configurable augmented PNG variants

This module knows nothing about fonts, transliteration, or metadata rows.
It receives an image (as a file path or numpy array) and returns augmented
images *plus the exact parameters used*, so the caller (metadata_manager.py)
can record them for reproducibility (spec section 12).

Engine choice: OpenCV. Each transform here samples its own randomized
parameter (e.g. rotation angle, blur sigma) up front and applies it
deterministically, so the returned parameter dict always reflects exactly
what was applied to that specific image -- never an approximation.

All augmentations are intentionally conservative (spec section 10/19):
they must degrade the image realistically without destroying the identity
of the Ranjana glyphs.
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.image import load_cv2_image, save_cv2_image  # noqa: E402


class AugmentationError(Exception):
    """Raised when an image cannot be loaded or augmented."""


@dataclass(frozen=True)
class AugmentationResult:
    augmentation_type: str
    image: np.ndarray
    parameters: dict


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AugmentationConfig:
    """Ranges augmentations sample from. Conservative defaults per spec section 10."""

    # A. Rotation
    rotation_angle_range: tuple[float, float] = (-2.5, 2.5)

    # B. Blur
    blur_sigma_range: tuple[float, float] = (0.4, 1.1)

    # C. Noise
    noise_sigma_range: tuple[float, float] = (4.0, 12.0)  # gaussian noise std, 0-255 scale
    jpeg_quality_range: tuple[int, int] = (55, 85)

    # D. Scale/Shear
    scale_range: tuple[float, float] = (0.94, 1.06)
    shear_range_deg: tuple[float, float] = (-3.0, 3.0)

    # Border color used when rotation/shear exposes empty canvas area.
    # Defaults to white to match the default white rendering background.
    border_color: tuple[int, int, int] = (255, 255, 255)

    seed: int | None = None


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_image(path: str) -> np.ndarray:
    """Load an image as BGR (OpenCV convention), Unicode-safe on Windows."""
    p = Path(path)
    if not p.exists():
        raise AugmentationError(f"Image not found: {path}")
    try:
        img = load_cv2_image(p, flags=cv2.IMREAD_COLOR)
    except OSError as exc:
        raise AugmentationError(f"Failed to read image file {path}: {exc}") from exc
    if img is None:
        raise AugmentationError(f"Failed to decode image (possibly corrupt): {path}")
    return img


def save_image(image: np.ndarray, path: str) -> None:
    """Save an image in a Unicode-safe way on Windows."""
    try:
        save_cv2_image(image, path, ext=".png")
    except Exception as exc:
        raise AugmentationError(f"Failed to write image file {path}: {exc}") from exc


# ---------------------------------------------------------------------------
# Individual augmentations
# Each returns (augmented_image, parameters_dict) so callers can record
# exactly what was applied.
# ---------------------------------------------------------------------------

def apply_rotation(
    image: np.ndarray,
    config: AugmentationConfig,
    rng: random.Random,
) -> AugmentationResult:
    """Small rotation to simulate slight misalignment (spec 10.A)."""
    angle = rng.uniform(*config.rotation_angle_range)
    h, w = image.shape[:2]
    center = (w / 2, h / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=config.border_color,
    )
    return AugmentationResult(
        augmentation_type="rotation",
        image=rotated,
        parameters={"rotation_angle": round(angle, 3)},
    )


def apply_blur(
    image: np.ndarray,
    config: AugmentationConfig,
    rng: random.Random,
) -> AugmentationResult:
    """Mild Gaussian blur; glyph structure must remain readable (spec 10.B)."""
    sigma = rng.uniform(*config.blur_sigma_range)
    # kernel size derived from sigma, forced odd and >=3
    ksize = max(3, int(2 * round(3 * sigma) + 1))
    blurred = cv2.GaussianBlur(image, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
    return AugmentationResult(
        augmentation_type="blur",
        image=blurred,
        parameters={"blur_sigma": round(sigma, 3), "kernel_size": ksize},
    )


def apply_noise(
    image: np.ndarray,
    config: AugmentationConfig,
    rng: random.Random,
) -> AugmentationResult:
    """
    Mild degradation: Gaussian sensor noise + light JPEG-compression
    artifacts, simulating realistic capture/storage degradation (spec 10.C).
    """
    noise_sigma = rng.uniform(*config.noise_sigma_range)
    jpeg_quality = rng.randint(*config.jpeg_quality_range)

    noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(
        0, noise_sigma, image.shape
    )
    noisy = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Round-trip through JPEG encoding in memory to add compression artifacts.
    success, encoded = cv2.imencode(
        ".jpg", noisy, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
    )
    if not success:
        raise AugmentationError("JPEG encode step failed during noise augmentation")
    degraded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    return AugmentationResult(
        augmentation_type="noise",
        image=degraded,
        parameters={
            "noise_sigma": round(noise_sigma, 3),
            "jpeg_quality": jpeg_quality,
        },
    )


def apply_scale_shear(
    image: np.ndarray,
    config: AugmentationConfig,
    rng: random.Random,
) -> AugmentationResult:
    """Slight scale + shear affine variation (spec 10.D)."""
    scale_x = rng.uniform(*config.scale_range)
    scale_y = rng.uniform(*config.scale_range)
    shear_deg = rng.uniform(*config.shear_range_deg)
    shear = np.tan(np.radians(shear_deg))

    h, w = image.shape[:2]
    cx, cy = w / 2, h / 2

    # Compose: translate to origin -> scale+shear -> translate back
    M = np.array(
        [
            [scale_x, shear, cx - cx * scale_x - cy * shear],
            [0, scale_y, cy - cy * scale_y],
        ],
        dtype=np.float32,
    )

    warped = cv2.warpAffine(
        image,
        M,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=config.border_color,
    )
    return AugmentationResult(
        augmentation_type="scale",
        image=warped,
        parameters={
            "scale_x": round(scale_x, 4),
            "scale_y": round(scale_y, 4),
            "shear_deg": round(shear_deg, 3),
        },
    )


# Registry mapping augmentation_type name -> function. New augmentation
# types (contrast, brightness, perspective, ...) can be added here without
# touching calling code (spec section 11).
AUGMENTATION_REGISTRY: dict[str, Callable] = {
    "rotation": apply_rotation,
    "blur": apply_blur,
    "noise": apply_noise,
    "scale": apply_scale_shear,
}

DEFAULT_AUGMENTATION_TYPES: list[str] = ["rotation", "blur", "noise", "scale"]

# Fixed canonical ordering used to number AUG_001, AUG_002, ... filenames.
# This is deliberately independent of whatever subset/order a particular
# generation run requests, so "rotation" is always AUG_001 etc. regardless
# of which augmentations were selected -- keeping filenames stable across
# incremental runs even if the requested augmentation set changes later.
AUGMENTATION_ORDER: list[str] = list(AUGMENTATION_REGISTRY.keys())


def augmentation_index(augmentation_type: str) -> int:
    """1-based position of augmentation_type in the canonical order, for AUG_NNN naming."""
    try:
        return AUGMENTATION_ORDER.index(augmentation_type) + 1
    except ValueError:
        raise AugmentationError(
            f"Unknown augmentation_type {augmentation_type!r}; cannot assign AUG index. "
            f"Known types: {AUGMENTATION_ORDER}"
        )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def generate_augmentations(
    image: np.ndarray,
    augmentation_types: list[str] | None = None,
    config: AugmentationConfig = AugmentationConfig(),
) -> list[AugmentationResult]:
    """
    Generate one augmented variant for each requested augmentation type.

    Parameters
    ----------
    image: np.ndarray
        The original rendered image (as loaded by load_image()).
    augmentation_types: list[str] | None
        Which augmentations to apply. Defaults to DEFAULT_AUGMENTATION_TYPES
        (rotation, blur, noise, scale) -- the spec's default 4.
    config: AugmentationConfig
        Parameter ranges to sample from.

    Returns
    -------
    list[AugmentationResult]
        One result per requested augmentation type, each carrying the
        augmented image and the exact parameters used.
    """
    types = augmentation_types or DEFAULT_AUGMENTATION_TYPES
    rng = random.Random(config.seed)

    results = []
    for aug_type in types:
        if aug_type not in AUGMENTATION_REGISTRY:
            raise AugmentationError(
                f"Unknown augmentation_type {aug_type!r}. "
                f"Available: {sorted(AUGMENTATION_REGISTRY)}"
            )
        fn = AUGMENTATION_REGISTRY[aug_type]
        results.append(fn(image, config, rng))
    return results


if __name__ == "__main__":
    # Quick manual smoke test: python scripts/augmentation.py
    project_root = Path(__file__).resolve().parent.parent
    src = project_root / "datasets" / "raw" / "images" / "words" / "W000001_F001_ORIGINAL.png"
    if not src.exists():
        raise SystemExit(f"Run renderer.py first to produce {src}")

    img = load_image(str(src))
    results = generate_augmentations(img, config=AugmentationConfig(seed=42))

    for r in results:
        out_path = src.parent / f"W000001_F001_{r.augmentation_type.upper()}.png"
        save_image(r.image, str(out_path))
        print(f"{r.augmentation_type:10s} params={r.parameters} -> {out_path.name}")
