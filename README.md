# RanjanaOCR

Modular optical character recognition (OCR) research codebase for **Ranjana Lipi** glyphs and words, outputting Unicode NFC-normalized **IAST** transliterations. The repository supports two independent architectures—**CRNN + CTC** and **TrOCR**—operating over a **single centralized dataset** with unified evaluation and benchmarking tools.

---

## Project Structure

```text
RanjanaOCR/
├── app/                         # PySide6 desktop GUI for synthetic dataset generation
│   ├── main.py                  # GUI entrypoint
│   └── main_window.py           # Thin Qt interface delegating to scripts/
├── configs/                     # Separate architecture configuration files
│   ├── crnn.json                # CRNN + CTC hyperparameters & dataset/output defaults
│   └── trocr.json               # TrOCR fine-tuning hyperparameters & preprocessing defaults
├── datasets/                    # Single source of truth for all dataset assets
│   ├── README.md                # Detailed dataset placement, schema, and loader guide
│   ├── raw/images/              # Generated locally; excluded from Git
│   ├── annotations/labels.csv   # Generated locally from metadata; required for training
│   ├── metadata/metadata.csv    # Generated locally for incremental rendering
│   ├── splits/shared_splits.csv # Generated locally by CRNN preflight
│   └── vocabulary/
│       ├── characters.csv       # 1,869 Devanagari characters & IAST labels
│       └── words.csv            # 50,000 Devanagari words & IAST labels
├── evaluation/                  # Shared metrics & cross-architecture benchmarking
│   ├── README.md
│   ├── __init__.py
│   ├── metrics.py               # Unified macro/micro CER, WER, exact match, confusions
│   └── benchmark.py             # Side-by-side CRNN vs TrOCR benchmark report generator
├── fonts/                       # Ranjana OpenType/TrueType font registry & font files
│   ├── fonts.csv
│   ├── RanjanaFontA.ttf
│   └── RanjanaFontB.otf
├── models/                      # Separated model architectures
│   ├── __init__.py
│   ├── crnn/                    # CRNN + BiLSTM + CTC pipeline
│   │   ├── README.md
│   │   ├── __init__.py
│   │   ├── model.py             # CNN + BiLSTM + CTC architecture
│   │   ├── data.py              # Dataset loader, text-unit grouping, dynamic batch padding
│   │   ├── decoding.py          # Greedy and prefix beam-search CTC decoders
│   │   ├── runtime.py           # Config validation, seeding, atomic checkpoint I/O
│   │   ├── train.py             # CRNN training entrypoint
│   │   ├── validate_dataset.py  # Read-only corpus & CTC feasibility preflight
│   │   ├── evaluate.py          # CRNN split evaluation & confusion analysis
│   │   ├── predict.py           # Standalone CRNN inference
│   │   ├── smoke_test.py        # Synthetic CPU sanity check (no dataset required)
│   │   └── requirements-crnn.txt
│   └── trocr/                   # TrOCR (ViT + RoBERTa seq2seq) pipeline
│       ├── README.md
│       ├── __init__.py
│       ├── model.py             # TrOCR model/processor loader & generation config
│       ├── preprocessing.py     # CLAHE, polarity normalization, square-padding
│       ├── dataset.py           # labels.csv / shared_splits.csv dataset wrapper
│       ├── train.py             # Seq2SeqTrainer fine-tuning entrypoint
│       ├── evaluate.py          # TrOCR evaluation & confusion/metrics export
│       ├── evaluate_checkpoint.py # Backward-compatible alias for evaluate.py
│       ├── predict.py           # Standalone TrOCR inference
│       └── requirements-trocr.txt
├── outputs/                     # Model artifacts organized separately per architecture
│   ├── crnn/
│   │   ├── checkpoints/         # best.pt, last.pt, run_config.json, history.jsonl
│   │   ├── logs/                # Dataset validation & run logs
│   │   ├── predictions/         # Inference CSV outputs
│   │   └── evaluations/         # metrics.json, predictions.csv, confusions, samples PNG
│   ├── trocr/
│   │   ├── checkpoints/         # HF checkpoints, stage1_characters/, stage1_words/
│   │   ├── logs/
│   │   ├── predictions/
│   │   └── evaluations/
│   └── benchmarks/              # Cross-model comparison reports (JSON + Markdown)
├── scripts/                     # Dataset generation, augmentation, splitting & validation
│   ├── __init__.py
│   ├── transliteration.py       # Devanagari -> NFC IAST conversion & validation
│   ├── renderer.py              # PySide6/HarfBuzz complex Indic script rasterization
│   ├── augmentation.py          # Deterministic OpenCV rotation/blur/noise/scale
│   ├── metadata_manager.py      # Idempotent metadata.csv & labels.csv synchronization
│   ├── generate_dataset.py      # Full dataset generation orchestrator
│   ├── split_dataset.py         # Deterministic unit_id-level split assignment
│   └── validator.py             # Read-only corpus integrity cross-checks
├── tests/                       # Automated unit & integration tests (no training)
├── utils/                       # Shared portable utilities
│   ├── __init__.py
│   ├── paths.py                 # Dynamic project-root discovery & dataset path resolution
│   ├── text.py                  # Shared Unicode NFC & whitespace normalization
│   ├── image.py                 # Shared alpha-flatten, polarity, CLAHE, Unicode-safe I/O
│   ├── config.py                # Shared JSON config & artifact I/O
│   └── seed.py                  # Shared RNG seeding
├── pyproject.toml               # Pytest configuration
├── requirements.txt             # Full environment requirements
└── README.md                    # This file
```

---

## Portability Design

- **No hardcoded machine paths**: All scripts resolve `PROJECT_ROOT` dynamically via `utils.paths.get_project_root()` and store relative paths in configs and manifests. You can move or copy the entire `RanjanaOCR/` folder to another laptop without editing paths.
- **Portable image resolution**: `utils.paths.resolve_image_path()` resolves generated `datasets/raw/images/...` paths across machines.
- **Generated assets stay out of Git**: images, metadata, labels, split manifests, model outputs, and local environments are ignored. The vocabularies and bundled fonts are the reproducible inputs.

---

## Quickstart Workflow (On Your Training Machine)

### 1. Set Up the Clone on Windows

Open PowerShell in the cloned project folder. With Python 3.11 installed, create a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` below.

Install PyTorch matching your OS/CUDA driver from [pytorch.org](https://pytorch.org/get-started/locally/), then install project dependencies:

- **Full workspace (generation + TrOCR + CRNN + evaluation):**
  ```bash
  pip install -r requirements.txt
  ```
- **Rendering and CRNN training:**
  ```bash
  python -m pip install -r models/crnn/requirements-crnn.txt
  ```
- **TrOCR-only environment:**
  ```bash
  pip install -r models/trocr/requirements-trocr.txt
  ```

### 2. Render the Dataset

Run once for each vocabulary. The second run adds its rows to the same locally generated metadata and labels files:
```bash
python scripts/generate_dataset.py --vocabulary-csv datasets/vocabulary/characters.csv
python scripts/generate_dataset.py --vocabulary-csv datasets/vocabulary/words.csv
```
The renderer creates the images, `metadata.csv`, and `labels.csv`. Keep both CSVs on the training laptop. Metadata lets the second render retain the first render's rows and supports reruns. CRNN reads `labels.csv` at training time. See [datasets/README.md](datasets/README.md) for details.

### 3. Validate the Dataset

The shared split is used by mixed CRNN training and TrOCR. For character pretraining followed by word fine-tuning, run the corpus cross-check below and proceed to the two-stage commands.

```bash
# Corpus cross-check (generated metadata/labels, vocabularies, fonts, images)
python scripts/validator.py

# CRNN preflight + create a deterministic, split manifest with 80/10/10 word splits
python -m models.crnn.validate_dataset --create-splits
```

All character images go into training. Only words are divided 80/10/10. Each word stays in one split with all its fonts and augmentations. Repeated source spellings stay together, so a word that shares a spelling with a character unit goes into training.

| Vocabulary | Train images | Validation images | Test images |
| --- | ---: | ---: | ---: |
| Characters | 18,690 | 0 | 0 |
| Words | 400,000 | 50,000 | 50,000 |
| Total | 418,690 | 50,000 | 50,000 |

These counts assume the default ten training-eligible images per unit. If you already generated a manifest under the previous policy, remove `datasets/splits/shared_splits.csv` and rerun preflight to create the new manifest.

### 4. Train Models

**CRNN character pretraining followed by word fine-tuning**

```powershell
python -m models.crnn.train --stage characters --epochs 50 --output-dir outputs/crnn/stage1_characters
python -m models.crnn.train --stage words --init-from outputs/crnn/stage1_characters/best.pt --output-dir outputs/crnn/stage2_words
```

The two-stage commands create their own split manifests from the rendered data. Characters use one validation image per label. Words use 90/10 by word ID, with all rendered variants kept together. See the [CRNN training guide](models/crnn/README.md#character-pretraining-and-word-fine-tuning) for logging and resume commands.

**Mixed CRNN training using the shared split**
```powershell
python -m models.crnn.train --config configs/crnn.json --output-dir outputs/crnn/checkpoints/exp_01
```

**TrOCR matched to the two-stage CRNN runs**

Use the [matched TrOCR commands](models/trocr/README.md#match-the-completed-crnn-runs) to train on exactly the same image assignments, with the character checkpoint initializing word fine-tuning.

**TrOCR using the shared three-way split:**
```bash
python -m models.trocr.train \
    --config configs/trocr.json \
    --split-manifest datasets/splits/shared_splits.csv \
    --output-dir outputs/trocr/checkpoints/exp_01
```

*(Or use TrOCR's stage-wise slicing via `--start-line`, `--end-line`, and `--unit-types`; see [models/trocr/README.md](models/trocr/README.md).)*

### 5. Evaluate & Benchmark

**Evaluate CRNN:**
```bash
python -m models.crnn.evaluate \
    --checkpoint outputs/crnn/checkpoints/exp_01/best.pt \
    --split test \
    --output-dir outputs/crnn/evaluations/exp_01_test
```

**Evaluate TrOCR:**
```bash
python -m models.trocr.evaluate \
    --checkpoint outputs/trocr/checkpoints/exp_01/final \
    --split-manifest datasets/splits/shared_splits.csv \
    --split test \
    --output-dir outputs/trocr/evaluations/exp_01_test
```

**Compare CRNN vs TrOCR:**
```bash
python -m evaluation.benchmark \
    --run crnn=outputs/crnn/evaluations/exp_01_test/metrics.json \
    --run trocr=outputs/trocr/evaluations/exp_01_test/metrics.json \
    --output-dir outputs/benchmarks/exp_01_comparison
```

### 6. Standalone Inference

- **CRNN:**
  ```bash
  python -m models.crnn.predict --checkpoint outputs/crnn/checkpoints/exp_01/best.pt --input-dir path/to/images
  ```
- **TrOCR:**
  ```bash
  python -m models.trocr.predict --checkpoint outputs/trocr/checkpoints/exp_01/final --input-dir path/to/images
  ```
