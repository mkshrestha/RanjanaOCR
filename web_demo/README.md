# Ranjana OCR demo

Upload a cropped Ranjana character or word to compare CRNN and TrOCR. Each model produces IAST, which the backend also displays in Devanagari. The demo runs on your computer and uses the models' existing preprocessing.

## Start on the original project computer

The demo was verified with the local Python 3.11 installation and the CPU PyTorch runtime already downloaded under `outputs/.tools/print_capture/ocr_runtime`. Run these from the repository root, even if PowerShell is showing `(.venv)`.

```powershell
$env:PYTHONPATH = (Resolve-Path outputs/.tools/print_capture/ocr_runtime).Path
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m uvicorn web_demo.api:app --host 127.0.0.1 --port 8000
```

The checked-in setup below works for other environments with the inference dependencies installed. The local `.venv` on this computer uses Python 3.14 and the existing CPU PyTorch runtime uses Python 3.11.

## Start locally

Run from the repository root. Use the Python environment that contains your inference dependencies and the PyTorch build for your device.

```powershell
python -m pip install -r web_demo/requirements.txt
npm.cmd --prefix web_demo/frontend ci
npm.cmd --prefix web_demo/frontend run build
python -m uvicorn web_demo.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. If inference dependencies are missing, install the appropriate CRNN and TrOCR requirements from `models/crnn/requirements-crnn.txt` and `models/trocr/requirements-trocr.txt`.

The backend defaults to `outputs/crnn/stage1_characters/best.pt` and `outputs/trocr/stage1_characters/best`. The TrOCR path must point to an exported Hugging Face checkpoint directory containing both the trained model and its processor. To select other local checkpoints, set these variables before starting the server.

```powershell
$env:RANJANA_CRNN_CHECKPOINT = "outputs/crnn/stage1_characters/best.pt"
$env:RANJANA_TROCR_CHECKPOINT = "C:\path\to\exported-trocr-checkpoint"
```

Use checkpoints specialized for the same task when comparing models, such as both character-stage checkpoints for character crops. The interface shows when a checkpoint has not been configured and can return the other model's result independently.

For frontend development, keep FastAPI running on port 8000 and use `npm.cmd --prefix web_demo/frontend run dev` in a second terminal.
