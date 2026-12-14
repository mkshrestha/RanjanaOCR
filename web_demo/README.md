# Ranjana OCR demo

Choose **Character** or **Word**, then upload a single cropped image or try the matching sample. Select **Recognize** for IAST and Devanagari. Each mode runs only its own CRNN checkpoint. Switching modes keeps an uploaded image and clears the previous prediction.

## Document uploads

Select **Document**, upload a JPEG, PNG, WebP or PDF, then select **Recognize**. A PDF is rendered one page at a time. Change the page number and recognize again for another page. The limit is 10 MB per file, 12 megapixels per input image, 150 lines and 500 regions per page.

The layout module estimates slight skew, detects horizontal text bands, assigns detached marks and separates words using gaps through the main body. The word CRNN reads each crop at several scales using the line headline as an anchor. Select a box to inspect the predicted IAST and its Devanagari conversion. Amber flags indicate a missing reading or weak agreement across scales. Confident errors are possible. Switch scripts to copy or download the transcript.

Use upright, single-column typed pages with dark print, clear word spacing and even lighting. Paragraphs are inferred from line spacing. Punctuation uses shape heuristics. Check punctuation, unusual conjuncts and small vowel marks by hand. Tables, columns, handwriting and perspective-distorted photos are outside the tested scope.

The endpoint accepts multipart field `image` at `POST /api/document?page=1`. Each token has a box in pixels (left, top, width, height) relative to the deskewed width and height. Scale the boxes to the returned base64 JPEG preview. The server processes uploads in memory and does not save transcripts automatically.

## Word uploads

Use one complete word at its original resolution. Keep marks above and below the main strokes. Avoid stretching a word into a square. The Word tab automatically adjusts size and margins by default. Uncheck the option and run recognition again to compare the original framing. API callers can set `auto_fit=false` with `mode=word`.

The adapter checks ink bounds and estimates the headline position on a grayscale copy. It keeps already well-framed inputs or tries five aspect-preserving scales. The model reads grayscale pixels, and repeated readings contribute to a weighted vote. Document mode uses the same candidate scales with line-level alignment. The original model evaluation and character pipeline stay unchanged.

Run `python -m web_demo.benchmark_crops` from the repository root with the local word checkpoint, evaluation CSV and rendered images. It writes paired results to `outputs/benchmarks/web_crops/verification.csv`.

### Crop robustness check

On 50 distinct validation words from both fonts, separate from the 40-word development panel, the same CRNN checkpoint produced these exact word counts. Each row uses the same 50 images. JPEG conversion used quality 65. The square simulation preserves aspect ratio and fits ink to 58 pixels wide on a 64-pixel canvas.

| Input | Original pipeline | Auto-fit |
|---|---:|---:|
| Original render | 49 | 49 |
| JPEG only | 49 | 49 |
| Tight crop | 0 | 48 |
| Square | 13 | 42 |
| Square and JPEG | 7 | 42 |
| Large margins | 0 | 48 |
| Four-degree rotation | 48 | 48 |

These are controlled variations of synthetic images. They do not establish performance on arbitrary photos, handwritten material, unfamiliar fonts or clipped words. Auto-fit can run the model five times on a difficult crop.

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

If the default TrOCR export is absent, the demo can still use the archived ACER export at `outputs/archive/trocr/acer/stage1_characters/best`. An explicit `RANJANA_TROCR_CHECKPOINT` always takes precedence. Copying a DELL training export into the workspace does not switch the demo automatically.

The two CRNN defaults are shown below. Override these paths before starting the server if the weights are stored elsewhere.

```powershell
$env:RANJANA_CRNN_CHECKPOINT = "outputs/crnn/stage1_characters/best.pt"
$env:RANJANA_CRNN_WORD_CHECKPOINT = "outputs/crnn/stage2_words/best.pt"
$env:RANJANA_TROCR_CHECKPOINT = "C:\path\to\exported-trocr-checkpoint"
```

The frontend posts an image to `/api/recognize?mode=character` or `/api/recognize?mode=word`. The result keys are `crnn` and `crnn_word`, respectively. Older API callers that omit the mode retain the character CRNN and TrOCR comparison.

For frontend development, keep FastAPI running on port 8000 and use `npm.cmd --prefix web_demo/frontend run dev` in a second terminal.

Run `python -m web_demo.benchmark_document` with the local word evaluation CSV, rendered originals and word checkpoint. It constructs two synthetic pages of 30 matching validation words, rotates each by two degrees and JPEG-compresses it before recognition. These results measure a small synthetic sample only.

## Scoring page transcripts

Save the original Devanagari text and download the Devanagari prediction from Document mode. From the project root run

```powershell
python -m document_ocr.evaluate reference.txt prediction.txt --output comparison.json
```

Both scores use Unicode NFC and collapse whitespace. The first keeps punctuation and join controls. The second removes ZWJ and ZWNJ and treats Unicode punctuation as word boundaries. Digits, repeated halants and spelling differences remain errors. CER counts code points including spaces. WER uses whitespace-delimited tokens. The JSON includes a minimum-edit word alignment with one-based reference positions. Neither score measures physical layout.

The current CRNN vocabulary lacks numerals. Check digits manually even when no box is highlighted. The page reader attempts to separate narrow joins between tails and accents and recognizes common punctuation by shape. Amber review labels can indicate a suspicious leading fragment, an empty reading or disagreement between scales. They are not calibrated confidence estimates.
