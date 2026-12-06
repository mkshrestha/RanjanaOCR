"""
main_window.py

The PySide6 GUI. This file must not contain any core generation logic
(spec sections 8, 20): it only collects user input into a
GenerationConfig, hands it to generate_dataset() on a background thread,
and displays progress/results. All actual rendering, augmentation,
transliteration, and metadata work lives in scripts/.

Layout:
    - Vocabulary CSV picker
    - Font selection (checkable list, populated from fonts.csv)
    - Unit type filter (character / word)
    - Render settings (font size, padding, min width/height, colors)
    - Augmentation settings (which types, seed)
    - Live preview of a typed word in the selected font
    - Start button + progress bar + log/results panel
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap, QImage, QColor
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QListWidget,
    QListWidgetItem,
    QCheckBox,
    QSpinBox,
    QComboBox,
    QProgressBar,
    QPlainTextEdit,
    QFileDialog,
    QColorDialog,
    QSplitter,
    QMessageBox,
)

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from generate_dataset import GenerationConfig, GenerationSummary, generate_dataset  # noqa: E402
from renderer import RanjanaRenderer, RenderConfig, RenderError  # noqa: E402
from augmentation import DEFAULT_AUGMENTATION_TYPES, AUGMENTATION_REGISTRY  # noqa: E402


# NOTE on threading: generate_dataset() drives Qt's own rendering classes
# (QFontDatabase, QPainter, QImage via renderer.py). Those are not safe to
# call from a secondary QThread -- doing so was tested and reliably hangs
# the application. So generation runs on the main thread instead, and we
# keep the UI responsive by calling QApplication.processEvents() from the
# progress callback between units. This is the standard, safe pattern for
# a Qt app that must do GUI-thread-only rendering work in response to a
# user action.


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self, project_root: str):
        super().__init__()
        self.project_root = Path(project_root)
        self.setWindowTitle("Ranjana OCR Dataset Generator")
        self.resize(980, 700)

        self.background_color = "white"
        self.foreground_color = "black"
        self._preview_renderer: RanjanaRenderer | None = None

        self._build_ui()
        self._load_defaults()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)

        splitter = QSplitter(Qt.Horizontal)
        root_layout.addWidget(splitter)

        splitter.addWidget(self._build_config_panel())
        splitter.addWidget(self._build_run_panel())
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)

    def _build_config_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)

        # --- Vocabulary ---
        vocab_group = QGroupBox("Vocabulary")
        vocab_layout = QHBoxLayout(vocab_group)
        self.vocab_path_edit = QLineEdit()
        browse_vocab_btn = QPushButton("Browse...")
        browse_vocab_btn.clicked.connect(self._browse_vocabulary)
        vocab_layout.addWidget(self.vocab_path_edit)
        vocab_layout.addWidget(browse_vocab_btn)
        layout.addWidget(vocab_group)

        # --- Fonts ---
        fonts_group = QGroupBox("Fonts (select one or more)")
        fonts_layout = QVBoxLayout(fonts_group)
        self.fonts_list = QListWidget()
        fonts_layout.addWidget(self.fonts_list)
        layout.addWidget(fonts_group)

        # --- Unit types ---
        unit_group = QGroupBox("Process")
        unit_layout = QHBoxLayout(unit_group)
        self.word_checkbox = QCheckBox("Words")
        self.word_checkbox.setChecked(True)
        self.char_checkbox = QCheckBox("Characters")
        self.char_checkbox.setChecked(True)
        unit_layout.addWidget(self.word_checkbox)
        unit_layout.addWidget(self.char_checkbox)
        layout.addWidget(unit_group)

        # --- Render settings ---
        render_group = QGroupBox("Rendering")
        render_form = QFormLayout(render_group)

        self.font_size_spin = QSpinBox()
        self.font_size_spin.setRange(8, 512)
        self.font_size_spin.setValue(64)
        render_form.addRow("Font size (px)", self.font_size_spin)

        self.padding_spin = QSpinBox()
        self.padding_spin.setRange(0, 200)
        self.padding_spin.setValue(20)
        render_form.addRow("Padding (px)", self.padding_spin)

        self.min_width_spin = QSpinBox()
        self.min_width_spin.setRange(0, 4000)
        self.min_width_spin.setValue(0)
        render_form.addRow("Min image width (0 = auto)", self.min_width_spin)

        self.min_height_spin = QSpinBox()
        self.min_height_spin.setRange(0, 4000)
        self.min_height_spin.setValue(0)
        render_form.addRow("Min image height (0 = auto)", self.min_height_spin)

        self.bg_color_btn = QPushButton()
        self.bg_color_btn.clicked.connect(lambda: self._pick_color("background"))
        render_form.addRow("Background color", self.bg_color_btn)

        self.fg_color_btn = QPushButton()
        self.fg_color_btn.clicked.connect(lambda: self._pick_color("foreground"))
        render_form.addRow("Text color", self.fg_color_btn)

        layout.addWidget(render_group)

        # --- Augmentation settings ---
        aug_group = QGroupBox("Augmentation")
        aug_layout = QVBoxLayout(aug_group)
        self.aug_checkboxes: dict[str, QCheckBox] = {}
        for aug_type in AUGMENTATION_REGISTRY:
            cb = QCheckBox(aug_type.capitalize())
            cb.setChecked(aug_type in DEFAULT_AUGMENTATION_TYPES)
            self.aug_checkboxes[aug_type] = cb
            aug_layout.addWidget(cb)

        seed_row = QHBoxLayout()
        seed_row.addWidget(QLabel("Seed"))
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2_147_483_647)
        self.seed_spin.setValue(42)
        seed_row.addWidget(self.seed_spin)
        aug_layout.addLayout(seed_row)

        layout.addWidget(aug_group)

        self.validate_checkbox = QCheckBox("Run validation after generation")
        self.validate_checkbox.setChecked(True)
        layout.addWidget(self.validate_checkbox)

        layout.addStretch()
        return panel

    def _build_run_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)

        # --- Preview ---
        preview_group = QGroupBox("Preview")
        preview_layout = QVBoxLayout(preview_group)

        preview_row = QHBoxLayout()
        self.preview_text_edit = QLineEdit()
        self.preview_text_edit.setPlaceholderText("Type Devanagari text to preview, e.g. कृष्ण")
        self.preview_font_combo = QComboBox()
        preview_btn = QPushButton("Preview")
        preview_btn.clicked.connect(self._update_preview)
        preview_row.addWidget(self.preview_text_edit)
        preview_row.addWidget(self.preview_font_combo)
        preview_row.addWidget(preview_btn)
        preview_layout.addLayout(preview_row)

        self.preview_label = QLabel("Preview will appear here")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumHeight(160)
        self.preview_label.setStyleSheet("border: 1px solid #999; background: white;")
        preview_layout.addWidget(self.preview_label)

        layout.addWidget(preview_group)

        # --- Run controls ---
        run_group = QGroupBox("Generate")
        run_layout = QVBoxLayout(run_group)

        self.start_button = QPushButton("Start Generation")
        self.start_button.clicked.connect(self._start_generation)
        run_layout.addWidget(self.start_button)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        run_layout.addWidget(self.progress_bar)

        self.status_label = QLabel("Idle")
        run_layout.addWidget(self.status_label)

        layout.addWidget(run_group)

        # --- Log / results ---
        log_group = QGroupBox("Log / Errors")
        log_layout = QVBoxLayout(log_group)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        log_layout.addWidget(self.log_view)
        layout.addWidget(log_group)

        return panel

    # ------------------------------------------------------------------
    # Defaults / population
    # ------------------------------------------------------------------

    def _load_defaults(self) -> None:
        default_vocab = self.project_root / "datasets" / "vocabulary" / "words.csv"
        self.vocab_path_edit.setText(str(default_vocab))
        self._set_color_button(self.bg_color_btn, self.background_color)
        self._set_color_button(self.fg_color_btn, self.foreground_color)
        self._populate_fonts()

    def _populate_fonts(self) -> None:
        self.fonts_list.clear()
        self.preview_font_combo.clear()
        fonts_csv = self.project_root / "fonts" / "fonts.csv"
        if not fonts_csv.exists():
            self._log(f"Font registry not found: {fonts_csv}")
            return

        with open(fonts_csv, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                item = QListWidgetItem(f"{row['font_id']} - {row['font_name']}")
                item.setData(Qt.UserRole, row["font_id"])
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked)
                self.fonts_list.addItem(item)
                self.preview_font_combo.addItem(f"{row['font_id']} - {row['font_name']}", row["font_id"])

    # ------------------------------------------------------------------
    # Interaction handlers
    # ------------------------------------------------------------------

    def _browse_vocabulary(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select vocabulary CSV", str(self.project_root / "datasets" / "vocabulary"),
            "CSV files (*.csv)"
        )
        if path:
            self.vocab_path_edit.setText(path)

    def _pick_color(self, which: str) -> None:
        color = QColorDialog.getColor()
        if not color.isValid():
            return
        name = color.name()
        if which == "background":
            self.background_color = name
            self._set_color_button(self.bg_color_btn, name)
        else:
            self.foreground_color = name
            self._set_color_button(self.fg_color_btn, name)

    @staticmethod
    def _set_color_button(button: QPushButton, color_name: str) -> None:
        button.setText(color_name)
        button.setStyleSheet(f"background-color: {color_name};")

    def _selected_font_ids(self) -> list[str]:
        ids = []
        for i in range(self.fonts_list.count()):
            item = self.fonts_list.item(i)
            if item.checkState() == Qt.Checked:
                ids.append(item.data(Qt.UserRole))
        return ids

    def _selected_unit_types(self) -> list[str]:
        types = []
        if self.word_checkbox.isChecked():
            types.append("word")
        if self.char_checkbox.isChecked():
            types.append("character")
        return types

    def _selected_augmentation_types(self) -> list[str]:
        return [t for t, cb in self.aug_checkboxes.items() if cb.isChecked()]

    def _update_preview(self) -> None:
        text = self.preview_text_edit.text().strip()
        if not text:
            self.preview_label.setText("Type some Devanagari text first")
            return
        font_id = self.preview_font_combo.currentData()
        if not font_id:
            self.preview_label.setText("No font available")
            return

        try:
            if self._preview_renderer is None:
                self._preview_renderer = RanjanaRenderer()
                self._preview_renderer.load_fonts_from_registry(
                    str(self.project_root / "fonts" / "fonts.csv")
                )
            cfg = RenderConfig(
                font_size_px=self.font_size_spin.value(),
                padding=self.padding_spin.value(),
                background_color=self.background_color,
                foreground_color=self.foreground_color,
            )
            qimage = self._preview_renderer.render_text(text, font_id, cfg)
            pixmap = QPixmap.fromImage(qimage)
            scaled = pixmap.scaled(
                self.preview_label.width(), self.preview_label.height(),
                Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self.preview_label.setPixmap(scaled)
        except RenderError as exc:
            self.preview_label.setText(f"Render error: {exc}")

    def _log(self, message: str) -> None:
        self.log_view.appendPlainText(message)

    def _start_generation(self) -> None:
        vocab_path = self.vocab_path_edit.text().strip()
        if not vocab_path or not Path(vocab_path).exists():
            QMessageBox.warning(self, "Missing vocabulary", "Please select a valid vocabulary CSV.")
            return

        font_ids = self._selected_font_ids()
        if not font_ids:
            QMessageBox.warning(self, "No fonts selected", "Please select at least one font.")
            return

        unit_types = self._selected_unit_types()
        if not unit_types:
            QMessageBox.warning(self, "Nothing to process", "Select Words and/or Characters.")
            return

        aug_types = self._selected_augmentation_types()

        config = GenerationConfig(
            project_root=str(self.project_root),
            vocabulary_csv=str(Path(vocab_path).relative_to(self.project_root))
            if Path(vocab_path).is_relative_to(self.project_root) else vocab_path,
            font_size_px=self.font_size_spin.value(),
            padding=self.padding_spin.value(),
            background_color=self.background_color,
            foreground_color=self.foreground_color,
            min_width=self.min_width_spin.value(),
            min_height=self.min_height_spin.value(),
            augmentation_types=aug_types,
            seed=self.seed_spin.value(),
            font_ids=font_ids,
            unit_types=unit_types,
            run_validation=self.validate_checkbox.isChecked(),
        )

        self.start_button.setEnabled(False)
        self.progress_bar.setValue(0)
        self.status_label.setText("Running...")
        self.log_view.clear()
        self._log("Starting generation...")

        def progress(current: int, total: int, unit_id: str) -> None:
            self._on_progress(current, total, unit_id)
            # keep the window responsive (repaint, allow the user to see
            # progress) without moving Qt rendering work off the main thread
            QApplication.processEvents()

        try:
            summary = generate_dataset(config, progress_callback=progress)
            self._on_finished(summary)
        except Exception as exc:  # surface any failure instead of crashing the app
            self._on_failed(str(exc))

    def _on_progress(self, current: int, total: int, unit_id: str) -> None:
        pct = int(current / total * 100) if total else 0
        self.progress_bar.setValue(pct)
        self.status_label.setText(f"Processing {unit_id} ({current}/{total})")

    def _on_finished(self, summary: GenerationSummary) -> None:
        self.progress_bar.setValue(100)
        self.status_label.setText("Done")
        self.start_button.setEnabled(True)
        self._log("")
        self._log("Generation summary")
        self._log("-------------------")
        self._log(f"Units processed:              {summary.units_processed}")
        self._log(f"Units skipped (translit err): {summary.units_skipped_transliteration_error}")
        self._log(f"Images rendered (original):   {summary.images_rendered}")
        self._log(f"Images augmented:             {summary.images_augmented}")
        self._log(f"Images/steps skipped:         {summary.images_skipped_existing}")
        self._log(f"Errors:                       {len(summary.errors)}")
        for err in summary.errors:
            self._log(f"  - {err}")

    def _on_failed(self, message: str) -> None:
        self.status_label.setText("Failed")
        self.start_button.setEnabled(True)
        self._log(f"FATAL ERROR: {message}")
        QMessageBox.critical(self, "Generation failed", message)


def run_app(project_root: str | None = None) -> int:
    root = project_root or str(Path(__file__).resolve().parent.parent)
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(root)
    window.show()
    return app.exec()
