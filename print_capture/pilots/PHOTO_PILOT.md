> Historical study. To replay, extract photo_pilot.zip inside archive/print_capture first.

## Photo-first pilot

Use `archive/print_capture/photo_pilot/print.pdf` with its own `print_manifest.csv`. Keep that pair together. Each sheet has four registration markers and a QR for automatic identification. Scanning is optional. Use the digital PDF as a controlled baseline. Phone captures measure the combined effects of printing and photographing. An optional scan of one finalist can help separate those effects.

| PDF position | Sheet ID | Grid | Cells | Sheets for 3,738 images |
|---|---|---|---:|---:|
| 1 | P007 | Five mixed bands | 202 | pilot only |
| 2 | P003 | 12 x 16 | 192 | 20 |
| 3 | P008 | 13 x 18 | 234 | 16 |
| 4 | P004 | 14 x 20 | 280 | 14 |
| 5 | P009 | 15 x 21 | 315 | 12 |
| 6 | P002 | 10 x 14 | 140 | 27 |
| 7 | P005 | 16 x 22 | 352 | 11 |
| 8 | P006 | 18 x 25 | 450 | 9 |
| 9 | P001 | 6 x 8 | 48 | 78 |

Print pages 1 through 8 once, A4, portrait, actual size at 100%, single-sided on the same white paper with the same printer. Page 9 is an optional original-spacing control. If paper is limited, pages 1 through 5 cover the central range. If you already printed the matching P007, reuse it. Go by the footer ID when identifying sheets.

### Collecting phone photos

Use the regular camera at 1x with flash, filters and document mode off. Photograph one flat sheet per frame. Fill most of the frame, leave a little space outside all four corners, focus on the lettering, and keep the QR clear. Transfer original JPEG or PNG files without messaging-app compression. Filenames are arbitrary. Save under `archive/print_capture/photo_pilot/photos/` in the relevant subfolder.

| Folder | What to do |
|---|---|
| daylight | Overhead, diffuse daylight on a plain surface |
| indoor | Overhead, ordinary room lighting on the same surface |
| side_shadow | Repeat daylight with a soft shadow across part of the page |
| tilt | Repeat daylight from a modest angle, about 15 to 20 degrees |
| patterned | Repeat daylight overhead on a patterned surface |

Start with daylight and indoor for every sheet. Repeat the other three conditions on at least the two leading full grids. For a stronger comparison, do all five on every sheet. Shuffle sheet order between conditions. Retain failed captures and save retries separately. Confirm the finalists with a fresh round on a different day or phone. Keep the same framing and avoid deliberately blurring real photos.

### Scoring

With CRNN dependencies, ReportLab, pypdfium2 and the character best.pt installed, run from the project root. An optional zxing-cpp installation enables fallback QR reading. The two runs score every real cell, first with the standard preprocessing and then with the estimated paper brightness correction. Keep input files unchanged between runs.

```powershell
python -m print_capture.pilots.photo_pilot score
python -m print_capture.pilots.photo_pilot score --normalize
python -m print_capture.pilots.photo_pilot compare
```

See `results_comparison.csv` and each results directory. Review `checks.csv` for failed pages before comparing successful cases. Marker and QR checks establish page identity and geometry. Inspect overlays with the existing recover command to check for clipped or empty glyphs. Each results directory also includes summary.csv with exact accuracy and micro CER, F001 and F002 counts correct out of n/2 each, and predictions.csv with individual errors. Use a fresh --output for later individual runs to preserve previous scores. The compare command reads the default results and results_normalized folders.

Compare n=140 on pages 2 through 8 (70 shared entries in both fonts). Use n=36 for the mixed bands or the original-spacing control. Different full-page totals include different samples. The mixed bands occupy fixed positions, so uneven lighting can favor a particular band. Count sheet failures separately, check both fonts and compare results within each lighting condition. Prefer the densest layout that holds up across repeat photos. Treat small differences as inconclusive until repeated. These are familiar rendered characters with known framing. Results measure recapture robustness. Separate evaluation is needed for unseen content, words and unstructured document photos.

### Reproducing the pilot

Create the density packet first if missing. Each prepare command requires a fresh destination. Archive the matching manifest with printed pages before moving any files.

```powershell
python -m print_capture.pilots.density
python -m print_capture.pilots.photo_pilot prepare
python -m print_capture.pilots.photo_pilot simulate
python -m print_capture.pilots.photo_pilot simulate --normalize
```

The simulations use a 300 dpi PDF raster, a 2560-pixel high synthetic camera frame, a lighting gradient, reduced light with noise, perspective, a patterned background, half resolution and stronger blur. Each variant changes one scenario relative to the reference camera frame. No real scanner or phone measurement is implied. All cells are extracted and a matched subset is scored in simulation.
