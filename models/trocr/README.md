# RanjanaOCR — TrOCR Fine-Tuning & Inference

Fine-tunes [TrOCR](https://arxiv.org/abs/2109.10282) (ViT encoder + RoBERTa text decoder) as image-to-token-sequence generation to read Ranjana Lipi glyphs/words and output IAST-transliterated text.

## Module Layout (`models/trocr/`)

| File | Purpose |
|---|---|
| `model.py` | Loads `TrOCRProcessor` and `VisionEncoderDecoderModel` and configures decoder/beam generation settings. |
| `preprocessing.py` | Alpha-flatten, light-background check, optional deskew/binarize (OFF by default), CLAHE (ON by default), and aspect-preserving square padding. |
| `dataset.py` | Reads `datasets/annotations/labels.csv` (with `--start-line`/`--end-line` slicing and per-class `stratified_holdout`) or `datasets/splits/shared_splits.csv`. |
| `train.py` | `Seq2SeqTrainer` training entrypoint using `configs/trocr.json` + CLI overrides; writes checkpoints and logs under `outputs/trocr/`. |
| `evaluate.py` | Evaluates a checkpoint over a `labels.csv` slice or shared split, writing `metrics.json`, `predictions.csv`, and `character_confusions.json` for benchmarking. |
| `evaluate_checkpoint.py` | Backward-compatible CLI alias forwarding to `evaluate.py`. |
| `predict.py` | Standalone inference over `--image` files or `--input-dir`, saving predictions to `outputs/trocr/predictions/`. |
| `requirements-trocr.txt` | TrOCR-specific Python dependencies (`transformers>=4.48.0,<5.0.0`). |

## Configuration

Default settings live in `configs/trocr.json`. Every setting can be overridden via CLI flags or by passing `--config path/to/custom.json`.

## Match the completed CRNN runs

Run from the same project folder and rendered dataset used for CRNN. The matched mode reads CRNN's saved `split.csv` for each stage and checks it against labels and render metadata. If running on another machine, copy both CRNN split files from the training machine or pass `--split-manifest` with the appropriate path. Use a fresh TrOCR output directory for each stage.

```powershell
python -m models.trocr.train --stage characters --epochs 50 --gradient-checkpointing --optim adafactor --output-dir outputs/trocr/stage1_characters
python -m models.trocr.train --stage words --epochs 50 --gradient-checkpointing --optim adafactor --init-from outputs/trocr/stage1_characters/best --output-dir outputs/trocr/stage2_words
```

- Characters default to `outputs/crnn/stage1_characters/split.csv` with **16,831 training and 1,859 validation images** for the full render.
- Words default to `outputs/crnn/stage2_words/split.csv` with **450,000 training and 50,000 validation images**. Each word's fonts and augmentations travel together.
- Each stage trains for 50 epochs by default, logs loss and validation metrics in `training_log.jsonl`, and exports the lowest-validation-CER model and its processor under `best/`. The word stage starts a fresh optimizer. To continue an interrupted run, repeat its settings with `--resume-from-checkpoint auto` and omit `--init-from`.
- Matched mode defaults to four images per device and four gradient accumulation steps, an effective batch of 16 on one GPU. Lower `--batch-size` and `--eval-batch-size` if GPU memory requires it, and adjust accumulation to keep the effective training batch consistent.
- Both architectures use their own preprocessing and optimizers. TrOCR starts from `microsoft/trocr-base-printed` by default, so report this as a comparison of two training pipelines with identical Ranjana image assignments and epoch budgets.

Evaluate the exported checkpoints on the validation rows copied from CRNN. The evaluator automatically loads the split and inference settings saved for each run.

```powershell
python -m models.trocr.evaluate --checkpoint outputs/trocr/stage1_characters/best --split validation
python -m models.trocr.evaluate --checkpoint outputs/trocr/stage2_words/best --split validation
```

These are validation scores. An independent final score requires additional held-out data.

## Matched training with IAST vocabulary extension

Start an independent character run with the same base model and CRNN split.

```powershell
python -m models.trocr.train --stage characters --extend-iast-vocab --gradient-checkpointing --optim adafactor --output-dir outputs/trocr/stage1_characters_iast
```

Use a fresh word-stage output folder and initialize from our own character-stage best export.

```powershell
python -m models.trocr.train --stage words --extend-iast-vocab --gradient-checkpointing --optim adafactor --init-from outputs/trocr/stage1_characters/best --output-dir outputs/trocr/stage2_words_iast
```

The extension considers frequent Latin letter units (including combining marks) from training labels only, using `--min-token-count 20` by default. It also considers the 13 letters from Friend B's run regardless of frequency: `ś ḍ ḥ ḷ ḹ ṁ ṃ ṅ ṇ ṛ ṝ ṣ ṭ`. Only units that originally require multiple tokens and decode correctly as a single added token are appended. Existing token IDs and their weights are retained. If the extended character run is selected, point the word run's `--init-from` to `outputs/trocr/stage1_characters_iast/best` to inherit its vocabulary. New decoder entries start from the mean of the old pieces for each letter. The trainer checks all target labels for round-trip decoding, records the extension in `run_config.json`, and saves the tokenizer with the model in checkpoints and `best/`.

To resume, use the same run directory and settings, omit `--init-from`, and add `--resume-from-checkpoint auto`. The saved checkpoint supplies the tokenizer and resized decoder. To compare with the original tokenizer, use the same Stage 1 export, training budget, split and decoding settings in a separate run without `--extend-iast-vocab`.

## Legacy training commands

### Option A: Stage-Wise Slicing (`labels.csv` + per-class holdout)

Stage 1 — characters (`datasets/annotations/labels.csv` rows `0–18,689`):

```bash
python -m models.trocr.train \
    --config configs/trocr.json \
    --start-line 0 --end-line 18690 \
    --unit-types character \
    --output-dir outputs/trocr/checkpoints/stage1_characters \
    --epochs 15
```

Continue from Stage 1 onto words (`datasets/annotations/labels.csv` rows `18,690–518,689`):

```bash
python -m models.trocr.train \
    --pretrained outputs/trocr/checkpoints/stage1_characters/final \
    --start-line 18690 \
    --unit-types word \
    --output-dir outputs/trocr/checkpoints/stage2_words \
    --epochs 8
```

### Option B: Shared three-way split

```bash
python -m models.trocr.train \
    --config configs/trocr.json \
    --split-manifest datasets/splits/shared_splits.csv \
    --unit-types word \
    --output-dir outputs/trocr/checkpoints/shared_words
```

## Evaluation & Inference

Evaluate a checkpoint on the shared `test` split:

```bash
python -m models.trocr.evaluate \
    --checkpoint outputs/trocr/checkpoints/shared_words/final \
    --split-manifest datasets/splits/shared_splits.csv \
    --split test \
    --unit-types word \
    --output-dir outputs/trocr/evaluations/shared_words_test
```

Run standalone inference on images:

```bash
python -m models.trocr.predict \
    --checkpoint outputs/trocr/checkpoints/shared_words/final \
    --input-dir path/to/images \
    --output-csv outputs/trocr/predictions/predictions.csv
```

## Preprocessing Notes

- **Deskew and binarize default to OFF**: `scripts/augmentation.py` already applies rotation, blur, and JPEG/noise augmentations so the ViT encoder learns robustness end-to-end. Use `--deskew` / `--binarize` only when consistently preprocessing real manuscript scans for both training and inference.
- **CLAHE defaults to ON**: Normalizes uneven illumination with minimal distortion on clean renders.
- **Padding to square**: Preserves glyph aspect ratios across narrow and wide akṣaras.

## Word pilots and recovery

The historical pilots use the original Dell IAST checkpoints in `outputs/archive/trocr/dell/` and fall back to the original `outputs/trocr/` paths on machines that still have them. Historical results are in `outputs/archive/trocr/dell/experiments/`.

Run one command at a time from the project root on the CUDA computer.
Each writes a timestamped folder with a summary.csv and logs under
`outputs/benchmarks/trocr/`. Add `--dry-run` to preview commands.

```powershell
python -m models.trocr.experiments speed
python -m models.trocr.experiments decode
python -m models.trocr.experiments quality
```

Decode compares greedy and four beams on 2,000 seeded validation images
from checkpoint-28125 with a generation limit of 65. The ordered row hashes
must match. Use `--checkpoint PATH` for another word checkpoint. Keep the
original stage run_config.json and split.csv alongside the checkpoint folder
for manifest verification. With a standalone checkpoint the runner uses the
CRNN stage 2 split and the evaluator's default preprocessing.

After quality, substitute the chosen LR and effective batch in this example.

```powershell
python -m models.trocr.experiments warmup --lr 1e-5 --effective 32
```

Warmup compares 10%, 5%, and 1% over 16,000 training image presentations
and the same 2,000 seeded validation images. These short schedules screen
settings. Confirm promising results on all 50,000 validation images using
the standalone evaluator without --sample-size. Pilots save no weights.

Full word runs save recovery checkpoints every 1,000 optimizer steps by
default. Set --recovery-steps 0 for epoch-only saves. The trainer keeps
three checkpoints including the best validation CER checkpoint once available.
For a restart, repeat the original full training command with the same
settings and output directory, replacing --init-from PATH with
--resume-from-checkpoint auto. If the latest save was interrupted, use
--resume-from-checkpoint PATH pointing to the last complete checkpoint.
The ETA uses elapsed time since launch and can underestimate validation time.
