"""
renderer.py

Responsible for exactly one thing in the pipeline:

    Devanagari text + Ranjana font  --->  Original PNG image

This module owns font loading and complex Indic script shaping/rasterization.
It knows nothing about IAST, augmentation, or metadata.

Implementation notes
---------------------
Rendering uses PySide6 (Qt). Qt's text layout engine performs complex
script shaping (HarfBuzz-backed on Linux) which correctly handles:

    - independent vowels / consonants
    - dependent vowel signs (mātrās)
    - virāma/halant, conjunct consonant formation
    - anusvāra, visarga, chandrabindu
    - ligatures and glyph reordering/substitution (GSUB)
    - combining mark positioning (GPOS)

as long as the font declares proper OpenType 'deva'/'dev2' script tables
(both bundled Ranjana fonts do; verified via fontTools inspection: GSUB
features include half/blwf/vatu/pres/akhn, GPOS includes abvm/blwm).

We deliberately do NOT draw glyph-by-glyph. We hand Qt the full Devanagari
string and let its shaping engine + the font's GSUB/GPOS tables do the work,
then rasterize the shaped result as one unit.

Canvas sizing: rather than guessing a fixed image size (which risks
clipping tall/wide conjuncts or leaving excessive empty space), we first
measure the shaped text's bounding box with the target font, then build
a canvas sized to that measurement plus configured padding.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# Must be set before importing Qt GUI classes if no display is available.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt, QRect, QRectF
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QFontMetrics,
    QGuiApplication,
    QImage,
    QPainter,
)


class RenderError(Exception):
    """Raised when text cannot be rendered (bad font, load failure, etc.)."""


@dataclass(frozen=True)
class RenderConfig:
    """Configurable rendering parameters (spec section 8)."""

    font_size_px: int = 64
    padding: int = 20
    background_color: str = "white"
    foreground_color: str = "black"
    min_width: int = 0
    min_height: int = 0
    antialiasing: bool = True


@dataclass(frozen=True)
class LoadedFont:
    """A registered Ranjana font ready for rendering."""

    font_id: str
    font_name: str
    font_path: str
    qt_family: str


class RanjanaRenderer:
    """
    Loads Ranjana fonts once and renders Devanagari strings through them.

    A single QGuiApplication instance is required for any Qt font/painting
    operations. We create exactly one, lazily, and reuse it — Qt does not
    support multiple QGuiApplication instances in one process.
    """

    _qt_app: Optional[QGuiApplication] = None

    def __init__(self):
        self._ensure_qt_app()
        self._loaded_fonts: dict[str, LoadedFont] = {}

    @classmethod
    def _ensure_qt_app(cls) -> None:
        if QGuiApplication.instance() is None:
            # argv list must stay alive per Qt docs; a short-lived local
            # list is fine here since QGuiApplication copies what it needs.
            cls._qt_app = QGuiApplication([])
        else:
            cls._qt_app = QGuiApplication.instance()

    def load_font(
        self, font_id: str, font_name: str, font_path: str, stored_path: str | None = None
    ) -> LoadedFont:
        """
        Register a .ttf/.otf font file with Qt's font database.

        `font_path` is used to actually locate and load the file (may be
        absolute). `stored_path`, if given, is what gets recorded on the
        returned LoadedFont (and therefore in metadata.csv) -- this lets
        callers keep the registry's original relative path in metadata for
        portability, while still resolving an absolute path for loading.

        Raises RenderError if the file is missing or Qt fails to parse it.
        """
        path = Path(font_path)
        if not path.exists():
            raise RenderError(f"Font file not found: {font_path}")
        if path.suffix.lower() not in (".ttf", ".otf"):
            raise RenderError(
                f"Unsupported font extension {path.suffix!r} for {font_path}; "
                "only .ttf and .otf are supported"
            )

        qt_font_id = QFontDatabase.addApplicationFont(str(path))
        if qt_font_id == -1:
            raise RenderError(f"Qt failed to load font: {font_path}")

        families = QFontDatabase.applicationFontFamilies(qt_font_id)
        if not families:
            raise RenderError(f"Font loaded but exposes no family name: {font_path}")

        loaded = LoadedFont(
            font_id=font_id,
            font_name=font_name,
            font_path=stored_path if stored_path is not None else str(path),
            qt_family=families[0],
        )
        self._loaded_fonts[font_id] = loaded
        return loaded

    def load_fonts_from_registry(self, fonts_csv_path: str) -> dict[str, LoadedFont]:
        """
        Load every font listed in fonts.csv (font_id,font_name,font_path).

        Paths in fonts.csv are resolved relative to the CSV's own directory
        if they are not already absolute, so the registry stays portable.
        """
        import csv

        csv_path = Path(fonts_csv_path)
        if not csv_path.exists():
            raise RenderError(f"Font registry not found: {fonts_csv_path}")

        project_root = csv_path.parent.parent  # fonts/fonts.csv -> project root
        with open(csv_path, encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                registry_path = row["font_path"]  # kept as-is for metadata portability
                load_path = registry_path
                if not os.path.isabs(load_path):
                    load_path = str(project_root / load_path)
                self.load_font(
                    row["font_id"], row["font_name"], load_path, stored_path=registry_path
                )

        return dict(self._loaded_fonts)

    def get_font(self, font_id: str) -> LoadedFont:
        if font_id not in self._loaded_fonts:
            raise RenderError(
                f"Font {font_id!r} is not loaded. Call load_font()/"
                "load_fonts_from_registry() first."
            )
        return self._loaded_fonts[font_id]

    def render_text(
        self,
        text: str,
        font_id: str,
        config: RenderConfig = RenderConfig(),
    ) -> QImage:
        """
        Render `text` (Devanagari) using the font registered under `font_id`.

        Returns a QImage sized to fit the shaped text plus padding. Caller
        (generate_dataset.py) is responsible for saving it to disk.
        """
        if not text or not text.strip():
            raise RenderError("Cannot render empty text")

        loaded = self.get_font(font_id)

        qfont = QFont(loaded.qt_family)
        qfont.setPixelSize(config.font_size_px)

        metrics = QFontMetrics(qfont)
        # boundingRect on QFontMetrics goes through the same Qt text layout
        # (and therefore the same HarfBuzz shaping) used at draw time, so
        # measured size matches what will actually be painted.
        text_rect: QRect = metrics.boundingRect(text)

        content_width = max(text_rect.width(), 1)
        content_height = max(text_rect.height(), metrics.height())

        width = max(content_width + 2 * config.padding, config.min_width)
        height = max(content_height + 2 * config.padding, config.min_height)

        image = QImage(width, height, QImage.Format_ARGB32)
        image.fill(QColor(config.background_color))

        painter = QPainter(image)
        try:
            if config.antialiasing:
                painter.setRenderHint(QPainter.Antialiasing)
                painter.setRenderHint(QPainter.TextAntialiasing)
            painter.setFont(qfont)
            painter.setPen(QColor(config.foreground_color))
            draw_rect = QRectF(0, 0, width, height)
            painter.drawText(draw_rect, Qt.AlignCenter, text)
        finally:
            painter.end()

        return image

    def render_to_file(
        self,
        text: str,
        font_id: str,
        output_path: str,
        config: RenderConfig = RenderConfig(),
    ) -> tuple[int, int]:
        """
        Render `text` and save it as a PNG. Returns (width, height).
        Creates parent directories automatically if missing.
        """
        image = self.render_text(text, font_id, config)

        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if not image.save(str(out_path), "PNG"):
            raise RenderError(f"Failed to save rendered image to {output_path}")

        return image.width(), image.height()


if __name__ == "__main__":
    # Quick manual smoke test: python scripts/renderer.py
    renderer = RanjanaRenderer()
    project_root = Path(__file__).resolve().parent.parent
    renderer.load_fonts_from_registry(str(project_root / "fonts" / "fonts.csv"))

    samples = ["कृष्ण", "संस्कृत", "विद्यालय", "क", "ख"]
    out_dir = project_root / "datasets" / "raw" / "images" / "words"
    cfg = RenderConfig(font_size_px=64, padding=20)

    for i, word in enumerate(samples, start=1):
        unit_id = f"W{i:06d}"
        for font_id in ("F001", "F002"):
            out_path = out_dir / f"{unit_id}_{font_id}_ORIGINAL.png"
            w, h = renderer.render_to_file(word, font_id, str(out_path), cfg)
            print(f"{word} [{font_id}] -> {out_path.name} ({w}x{h})")
