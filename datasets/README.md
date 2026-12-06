# Centralized RanjanaOCR Dataset Directory

This directory is the **single source of truth** for all Ranjana OCR dataset assets shared by both **TrOCR** (`models/trocr/`) and **CRNN** (`models/crnn/`), as well as the dataset generation/validation pipeline (`scripts/`).

Neither model duplicates images on disk; both architectures read from the exact same corpus and apply their architecture-specific preprocessing dynamically in memory.

---

## 1. Dataset Inputs and Generated Outputs

The vocabulary CSVs and bundled fonts are the inputs to check into Git. Images, metadata, labels, and split manifests are generated locally and excluded from Git.

```text
datasets/
├── raw/                                  # Generated images; excluded from Git
│   └── images/
│       ├── characters/                 # 1,869 character folders (18,690 PNGs)
│       │   └── <unit_id>_<IAST>/
│       │       ├── <unit_id>_<font_id>_ORIGINAL.png
│       │       └── <unit_id>_<font_id>_AUG_001.png ... AUG_004.png
│       ├── words/                      # 50,000 word folders (500,000 PNGs)
│       │   └── <unit_id>_<IAST>/
│       │       ├── <unit_id>_<font_id>_ORIGINAL.png
│       │       └── <unit_id>_<font_id>_AUG_001.png ... AUG_004.png
│       └── originals/                  # Clean unaugmented archive renders
│           ├── characters/             # 1,869 folders (3,738 PNGs)
│           └── words/                  # 50,000 folders (100,000 PNGs)
├── splits/                             # Generated shared split manifest
│   ├── train/
│   ├── val/
│   └── test/
├── annotations/
│   └── labels.csv                      # 518,690 rows (image_path,label):
│                                       #   rows 0–18,689       = characters (18,690)
│                                       #   rows 18,690–518,689 = words (500,000)
├── metadata/
│   └── metadata.csv                    # 518,690 rows of full sample provenance
└── vocabulary/
    ├── characters.csv                  # 1,869 character units (C000001–C001869)
    └── words.csv                       # 50,000 word units (W000001–W050000)
```

Render both vocabularies before training:

```bash
python scripts/generate_dataset.py --vocabulary-csv datasets/vocabulary/characters.csv
python scripts/generate_dataset.py --vocabulary-csv datasets/vocabulary/words.csv
```

Each run appends to the same generated metadata and derives a fresh `labels.csv`. Keep `metadata.csv` between the two runs; it is needed for incremental/idempotent rendering. Generated images and metadata do not need to be pushed to GitHub. `labels.csv` is required at training time but is recreated by the generator.

---

## 2. Annotation & Metadata Schemas

### `datasets/annotations/labels.csv` (Required by both TrOCR & CRNN)
Two-column UTF-8 CSV with header `image_path,label`:

```csv
image_path,label
datasets/raw/images/characters/C000001_ka/C000001_F001_ORIGINAL.png,ka
datasets/raw/images/words/W000001_ūḍha/W000001_F001_ORIGINAL.png,ūḍha
```

- `image_path`: Project-root-relative path pointing directly into `datasets/raw/images/...` (forward slashes). `utils.paths.resolve_image_path()` also resolves legacy `data/images/...` paths if external CSVs are supplied.
- `label`: Unicode NFC-normalized IAST transcription.

### `datasets/metadata/metadata.csv` (Generated provenance for incremental rendering)
Columns:
`sample_id, unit_id, image_name, image_path, original_archive_path, source_text, iast_text, font_id, font_name, font_path, font_size, unit_type, image_width, image_height, augmentation_type, augmentation_parameters, parent_sample_id, split`

CRNN can use metadata to group samples by `unit_id`; if metadata is absent, it infers the unit from the generated image path. All fonts and augmentation variants of one vocabulary unit remain together in a split.

### `datasets/vocabulary/characters.csv` & `datasets/vocabulary/words.csv`
Columns:
`word_id, source_text, label, unit_type`

Used by `scripts/generate_dataset.py`, `scripts/validator.py`, and `app/main.py` to render and validate Devanagari units and their IAST labels.

### `datasets/splits/shared_splits.csv` (Generated split manifest)
Columns:
`image_path, label, group_key, split`

- `split` is one of `train`, `validation`, or `test`.
- Generate with `python -m models.crnn.validate_dataset --create-splits`. All character units go into training. Word units use the configured ratios (default 80/10/10), with every font and variant of a unit kept together. Repeated source spellings share a split, including words with the same spelling as a character unit.

---

## 3. How TrOCR and CRNN Process & Access the Dataset

Both pipelines share:
- **Path resolution**: `utils/paths.py` (`get_dataset_paths`, `resolve_image_path`)
- **Unicode normalization**: `utils/text.py` (`NFC` normalization + optional edge-whitespace stripping)
- **Common image hygiene**: `utils/image.py` (alpha flattening onto white background, dark-background inversion, CLAHE local contrast normalization)

From that shared foundation, each architecture applies its own on-the-fly transforms in memory:

| Stage | TrOCR (`models/trocr/preprocessing.py`) | CRNN (`models/crnn/data.py`) |
|---|---|---|
| Input channels | RGB (grayscale converted back to 3-channel RGB) | 1-channel grayscale tensor `[1, H, W]` |
| Geometry | Aspect-preserving pad to square (+ margin), resized by `TrOCRProcessor` | Aspect-preserving resize to `image_height` (default `64`), clamped to `max_width` (`1536`), dynamic right-padding per batch |
| Normalization | `TrOCRProcessor` mean/std normalization | Scaled to `[0.0, 1.0]` |
| Target encoding | RoBERTa BPE tokenizer IDs (`-100` for padding) | Character vocabulary indices (`0` reserved for CTC blank) |

---

## 4. Known Data Notes

- **Candra vowels reconciled**: 88 word units containing Devanagari candra marks (`ऑ`/`ॉ`, `ऍ`/`ॅ`) now consistently use `ŏ`/`ĕ` across `datasets/vocabulary/words.csv`, `datasets/metadata/metadata.csv`, `datasets/annotations/labels.csv`, and their folder names.
- **Corrected source entry (`W039933`)**: normalized the invalid nukta spelling to `"तथ्याङ्क"` with IAST label `"tathyāṅka"`.
