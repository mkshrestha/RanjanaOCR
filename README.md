# RanjanaOCR

Recognize Ranjana characters and words as IAST with CRNN and TrOCR. The [web demo](web_demo/README.md) also displays Devanagari and supports single-column documents.

## Research approaches

| Approach | Character stage | Word stage | Where to start |
|---|---|---|---|
| [A - Rendered](research/A_rendered/README.md) | Rendered characters | Rendered words | Checkpoints, splits and scores |
| [B - Photographed](research/B_photographed/README.md) | Photographed characters | Photographed words | Capture 1 training ZIP and collection plan |
| [C - Transfer](research/C_transfer/README.md) | Reuse A | Fine-tune A's word model on photographed words | Parent models and evaluation protocol |

See [report evidence](research/README.md) for results and limitations. Links into outputs open local files on the master laptop. Cloning the repository supplies code, fonts and vocabulary. Transfer trained weights and photo packages separately.

## Web demo and evaluation

[Word crop checks](outputs/web_demo/word_crops/verification.csv) and [document results](outputs/web_demo/documents/) record previous predictions. Live requests use [word preprocessing](web_demo/word_crops.py), [document segmentation](document_ocr/__init__.py) and model checkpoints.

## Workspace

| Area | Contents |
|---|---|
| [datasets](datasets/README.md), [fonts](fonts/), [scripts](scripts/), [app](app/) | Vocabulary, rendering pipeline and desktop generator |
| [print_capture](print_capture/README.md) | Printable packets, photo registration, crops and augmentation |
| [CRNN](models/crnn/README.md), [TrOCR](models/trocr/README.md), [configs](configs/) | Shared architecture code and model settings |
| [evaluation](evaluation/README.md), [tests](tests/), [utils](utils/) | Metrics, automated checks and shared helpers |
| [document_ocr](document_ocr/), [web_demo](web_demo/README.md) | Page segmentation and demonstration |
| [outputs](outputs/) | Active datasets, training runs and evaluation results |
| [archive](archive/) | Past experiments, older print trials and recovery files |

## Rebuild the rendered data

Use a fresh clone for regeneration. Existing runs use their saved split CSVs.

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


### 3. Check and train

Run `python scripts/validator.py` from the project root. Follow [Approach A](research/A_rendered/README.md) for the matched two-stage runs. The optional mixed dataset workflow in the model guides uses a different split. Keep its results separate.
