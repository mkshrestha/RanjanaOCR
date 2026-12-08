# Print and recapture Ranjana characters

This module produces A4 sheets from the clean character originals and recovers labeled PNG crops from a scan or photo. Run the commands from the repository root.

Install the capture dependencies in your Python environment. The module uses the renderer's OpenCV, Pillow, and NumPy plus ReportLab.

```powershell
python -m pip install "opencv-python-headless>=4.9" Pillow numpy reportlab
```

## Full character collection

The full print job contains 1,869 character entries in both fonts. It uses 78 A4 pages, with 48 images on each full page and 42 on the last page. Use the PDF and its matching manifest from the same packet.

```text
datasets/raw/images/originals/characters/            Clean rendered source images
outputs/print_capture/full_characters/
  print_packet/                                     A4 PDF and print_manifest.csv
  captures/
    scans/                                          Full-page flatbed scans
    photos/                                         Full-page phone captures
  recovered/
    scans/                                          Scan crops and labels, one folder per capture
    photos/                                         Photo crops and labels, one folder per capture
  training/                                        Future augmentation and split outputs
```

Print single-sided at 100% on A4. Capture each complete page, with all four markers and the large QR visible. Save flatbed images as `captures/scans/P001_scan.png` (or use the file's actual JPEG extension). Save phone images as `captures/photos/P001_photo.jpg` or `P001_phone_document.jpg`. Use the page number printed on the sheet and keep the phone's original resolution. Record phone document-mode images under photos so their capture method stays clear.

Check that the print shop produces a legible first page before running the rest of the packet. Sample a page near the end as well. The cropper checks the QR and packet identity before exporting.

```powershell
$packet = "outputs/print_capture/full_characters"
python -m print_capture recover --manifest "$packet/print_packet/print_manifest.csv" --image "$packet/captures/scans/P001_scan.png" --output "$packet/recovered/scans/P001_preview"
python -m print_capture recover --manifest "$packet/print_packet/print_manifest.csv" --image "$packet/captures/photos/P001_photo.jpg" --capture-type photo --output "$packet/recovered/photos/P001_preview"
```

After checking each overlay, rerun the corresponding command with `--export` and use a new output directory such as `recovered/scans/P001` or `recovered/photos/P001`. The earlier pilot PDFs, captures, recovered crops, and scoring files are stored in `outputs/print_capture/pilot_archive.zip`. For future OCR checks, the Stage 1 checkpoint is at `outputs/crnn/stage1_characters/best.pt`.

The planned comparison with character pretraining uses two fonts for one chosen capture method, four augmented variants per original capture, and the same per-label holdout for the scratch and fine-tuned models. Save augmented data and split records under `training/` after recovery. Under that protocol, validation measures held-out variants of the collected captures. For a separate fresh-capture test, keep its sheets and all their derivatives out of training.

## Prepare and capture a pilot sheet

```powershell
python -m print_capture prepare --output outputs/print_capture/pilot
```

The pilot selects 24 entries across the inventory and places both fonts side by side in a 6-column by 8-row grid. New sheets print each original canvas with its margins and record the canvas bounds and pixel dimensions. Recovery uses that geometry to restore framing for each crop. Keep the PDF and matching CSV together. New sheets use a larger QR code, and recovery still recognizes the earlier layout. To make sheets for the full inventory later, use `--limit-units 0` and a new output directory.

Print the PDF on A4 at **actual size (100%)**. Scan the entire page, including the four corner markers and QR code, and save it as a PNG or JPEG. For a photo, keep the sheet flat and the whole page visible and use `--capture-type photo` in both commands below.

For difficult photos, install the optional QR fallback with `python -m pip install zxing-cpp`. Recovery tries it on the original capture and an expanded QR region when the built-in decoder cannot read the aligned QR. The decoded page and packet still have to match the manifest.

## Preview and export

```powershell
python -m print_capture recover --manifest outputs/print_capture/pilot/print_manifest.csv --image P001_scan.png --output outputs/print_capture/scan_preview
```

Open `scan_preview/overlay.png` and check that each box contains one glyph and that its neighbors stay outside the box. Recovery uses the markers to align the page and the QR to verify its identity against the manifest. Missing markers, an unreadable or mismatched QR, and obvious blank cells require review or recapture.

Once the overlay looks right, use the same capture and manifest with `--export` and a fresh output directory.

```powershell
python -m print_capture recover --manifest outputs/print_capture/pilot/print_manifest.csv --image P001_scan.png --output outputs/print_capture/P001_scan --export
```

The capture folder contains `overlay.png`, `capture_report.json`, `crops/`, and `scan_labels.csv`. CSV image paths are relative to that capture folder. The CSV preserves the source label, font, packet, page, and cell so you can trace any crop back to its printed original. The earlier pilot manifests are still supported and export grid-cell crops. The restored framing is intended for this known print layout. Evaluating arbitrary character photos requires a separate protocol that does not use reference image geometry.

For a fresh-capture evaluation, track the physical sheet and keep its repeat captures together. Apply augmentation only to training crops under that protocol.
