> Historical study. To replay, extract density_pilot.zip inside archive/print_capture first.

# Earlier print experiments

These packets predate the 16-sheet collection. For current work see [balanced characters](../CHARACTERS.md).

## Full character collection

The full print job contains 1,869 character entries in both fonts. It uses 78 A4 pages, with 48 images on each full page and 42 on the last page. Use the PDF and its matching manifest from the same packet.

```text
datasets/raw/images/originals/characters/            Clean rendered source images
archive/print_capture/full_characters/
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
$packet = "archive/print_capture/full_characters"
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

## Earlier one-sheet density pilot

Print only `archive/print_capture/density_pilot/print_one_page.pdf`. P007 is a unique page identifier in this packet. The six pages in simulations.pdf are for digital comparison. Do not regenerate the manifest after printing. The QR identifies a specific packet.

Use A4 actual size, black on white, all four corner markers visible. Capture a 300 dpi flatbed scan and an original-resolution straight-on phone photo. Save files in the pilot folder as scan.png and photo.jpg, changing the extensions below if needed.

Run from the repository root with the CRNN dependencies, ReportLab and pypdfium2 installed. The character checkpoint is outputs/crnn/stage1_characters/best.pt.

```powershell
$p = "archive/print_capture/density_pilot"
python -m print_capture recover --manifest "$p/print_manifest.csv" --image "$p/scan.png" --output "$p/scan_preview"
python -m print_capture recover --manifest "$p/print_manifest.csv" --image "$p/photo.jpg" --capture-type photo --output "$p/photo_preview"
```

Inspect both overlays before exporting. Use a new destination for each recapture.

```powershell
python -m print_capture recover --manifest "$p/print_manifest.csv" --image "$p/scan.png" --output "$p/scan_results" --export
python -m print_capture recover --manifest "$p/print_manifest.csv" --image "$p/photo.jpg" --capture-type photo --output "$p/photo_results" --export
python -m print_capture.pilots.benchmark_density --recovered "$p/scan_results"
python -m print_capture.pilots.benchmark_density --recovered "$p/photo_results"
```

Each export has 202 crops. Compare the 36 shared examples per band in density_summary.csv. The other cells fill the rows. Individual results are in density_predictions.csv. Each band has a fixed location, so lens distortion and lighting may influence the comparison. Confirm the chosen layout with one full sheet before bulk printing.

For a new packet use `python -m print_capture.pilots.density --output outputs/print_capture/new_pilot` then `python -m print_capture.pilots.benchmark_density --folder outputs/print_capture/new_pilot`. This reads the original full character manifest and prints only selected glyphs. Each new packet has its own QR and manifest. The benchmark tests full layouts using matched subsets of 48 and 140 where available. Compare rows with the same n. The scan and photo are synthetic simulations.
