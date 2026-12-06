# RanjanaOCR — CRNN + CTC Pipeline

A portable convolutional-recurrent neural network with CTC loss for Ranjana OCR. It shares the centralized `datasets/` corpus, `utils/` helpers, and `evaluation/metrics.py` definitions with TrOCR.

## Architecture

- **Input**: Grayscale, light-background image, aspect-preserving resize to `image_height` (default `64`) clamped at `max_width` (`1536`), with CLAHE enabled by default and dynamic right-padding per batch.
- **Visual encoder**: 4 Conv2D + BatchNorm2d + ReLU + MaxPool2d stages, downsampling width by `4`.
- **Sequence encoder**: Configurable multi-layer bidirectional LSTM (`lstm_hidden_size=256`, `lstm_layers=2`).
- **Head / loss**: Per-time-step character logits (class `0` reserved for CTC blank) trained with `CTCLoss(zero_infinity=True)`.
- **Decoding**: Greedy CTC collapse (default) or prefix beam search (`--decode beam`).
- **Vocabulary**: Deterministically sorted Unicode code points from NFC-normalized training labels.

## Module Layout (`models/crnn/`)

| File | Purpose |
|---|---|
| `model.py` | `CRNN` architecture and `ctc_minimum_steps` helper. |
| `data.py` | Labels/optional metadata reader, text-unit grouping, split manifest validation/creation, image preprocessing, and variable-width batching. |
| `decoding.py` | Greedy and prefix beam-search CTC decoders. |
| `runtime.py` | Config validation (`configs/crnn.json`), deterministic seeding, model factory, and atomic checkpoint serialization. |
| `train.py` | Training entrypoint with validation, `best.pt` / `last.pt` checkpoints, LR scheduler, early stopping, and training curve plots. |
| `validate_dataset.py` | Read-only image/label/split/CTC preflight; optionally generates `datasets/splits/shared_splits.csv`. |
| `evaluate.py` | Evaluates `validation` or `test` split and saves `metrics.json`, `predictions.csv`, `character_confusions.json`, and `prediction_samples.png`. |
| `predict.py` | Standalone inference on individual images or a folder of images. |
| `smoke_test.py` | CPU synthetic tensor/CTC/decoder/checkpoint sanity test (no dataset required). |
| `requirements-crnn.txt` | CRNN-only Python dependencies. |

## Environment Setup

Install the PyTorch build matching your OS/CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/), then install:

```bash
python -m pip install -r models/crnn/requirements-crnn.txt
```

## Dataset Validation & Split Preparation

Run read-only preflight (no training):

```bash
python -m models.crnn.validate_dataset --create-splits
```

Run the synthetic smoke test (requires PyTorch installed):

```bash
python -m models.crnn.smoke_test
```

By default the shared manifest is `datasets/splits/shared_splits.csv`. All characters go into training, and the configured 80/10/10 ratios apply to words. All variants and repeated source spellings stay together. Existing manifests are checked for coverage, label consistency, group leakage, and character placement.

## Configuration

Edit `configs/crnn.json` or pass `--config path/to/custom.json`. CLI flags override `--epochs`, `--batch-size`, `--learning-rate`, and `--num-workers`.

## Character pretraining and word fine-tuning

Render the character and word vocabularies using the root quickstart. Keep the renderer's labels and metadata files.

```powershell
python -m models.crnn.train --stage characters --epochs 50 --output-dir outputs/crnn/stage1_characters
python -m models.crnn.train --stage words --init-from outputs/crnn/stage1_characters/best.pt --output-dir outputs/crnn/stage2_words
```

The character stage holds out one image per distinct normalized transliteration label. Labels with a single sample stay in training. The stage defaults to 50 epochs and saves the checkpoint with the lowest validation CER.

The default character render yields 16,831 training images and 1,859 validation images. The word stage allocates 45,000 of the 50,000 word IDs to training and 5,000 to validation. With both fonts and four augmentations per original, this gives 450,000 training images and 50,000 validation images. Both fonts and all augmentations for a word stay together. Repeated source spellings share a split, and any word spelling present in the character corpus goes into training. There is no separate test split in this workflow. Word training starts from the character CNN, recurrent layers, CTC blank, and matching output symbols, with a fresh optimizer and scheduler. New output symbols use freshly initialized weights. The word epoch limit and early stopping come from the CRNN config. Use `--epochs` to set a different limit.

Each output directory contains `split.csv`, `run_config.json`, `history.jsonl` with per-epoch loss and validation metrics, `training_curves.png`, `best.pt`, and `last.pt`. To resume, use the same stage and output directory with `--resume-from` pointing to that stage's `last.pt`.

```powershell
python -m models.crnn.train --stage words --output-dir outputs/crnn/stage2_words --resume-from outputs/crnn/stage2_words/last.pt
python -m models.crnn.evaluate --checkpoint outputs/crnn/stage2_words/best.pt --split validation
```

## Mixed training

```bash
python -m models.crnn.train --output-dir outputs/crnn/checkpoints/experiment_01
```

To resume an interrupted run:

```bash
python -m models.crnn.train \
    --output-dir outputs/crnn/checkpoints/experiment_01 \
    --resume-from outputs/crnn/checkpoints/experiment_01/last.pt
```

## Evaluation & Inference

Evaluate on the held-out `test` split:

```bash
python -m models.crnn.evaluate \
    --checkpoint outputs/crnn/checkpoints/experiment_01/best.pt \
    --split test \
    --output-dir outputs/crnn/evaluations/experiment_01_test
```

Infer on standalone images:

```bash
python -m models.crnn.predict \
    --checkpoint outputs/crnn/checkpoints/experiment_01/best.pt \
    --input-dir path/to/images \
    --output-csv outputs/crnn/predictions/predictions.csv
```
