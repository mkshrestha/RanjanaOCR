# Combined phone pilot

Use the 14-page `archive/print_capture/combined_pilot/print.pdf` and the adjacent `print_manifest.csv` together. This packet replaces the earlier print recommendation. Keep the old manifests for any older physical sheets. Do not regenerate a packet after printing it.

## One print shop visit

Print all 14 pages once, A4 portrait, actual size at 100%, black on white, single-sided. Check that the top of the QR and all four black corner markers are intact on the first copy. The QR footprint measures 28.9 mm including white space. The large QR is specific to this combined pilot.

| PDF page | Footer ID | Contents | Cells |
|---|---|---|---:|
| 1 | P101 | Characters, five bands | 202 |
| 2 | P102 | 10 × 14 | 140 |
| 3 | P103 | 12 × 16 | 192 |
| 4 | P104 | 13 × 18 | 234 |
| 5 | P105 | 14 × 20 | 280 |
| 6 | P106 | 15 × 21 | 315 |
| 7 | P107 | 16 × 22 | 352 |
| 8 | P108 | 18 × 25 | 450 |
| 9 | P109 | Words, five bands | 69 |
| 10 | P110 | 4 × 14 | 56 |
| 11 | P111 | 5 × 16 | 80 |
| 12 | P112 | 6 × 18 | 108 |
| 13 | P113 | 7 × 20 | 140 |
| 14 | P114 | 8 × 22 | 176 |

Start with one regular camera photo per sheet. Use diffuse light, a flat surface and 1× zoom. Fill the frame with one page and leave space around every edge. Keep all four markers and the QR sharp. Transfer original JPEG or PNG files at full resolution, ideally with the paper occupying at least 2,400 pixels vertically. Save them in `photos/daylight/` under the combined pilot folder. Any unique filenames work. Additional shots in indoor, side_shadow, tilt and patterned are optional. Scans are optional.

## Scoring and recovery

Use an environment with the CRNN dependencies, ReportLab, pypdfium2 and OpenCV with ArUco support. The optional zxing-cpp package provides another QR reader. The two best.pt files are read from outputs/crnn/stage1_characters and outputs/crnn/stage2_words. The PDF and phone photos follow the same registered crop geometry.

```powershell
$p = "archive/print_capture/combined_pilot"
python -m print_capture.pilots.photo_pilot score --folder $p --normalize
python -m print_capture.pilots.combined --folder $p --pair "$p/results_normalized"
```

Read results_normalized/checks.csv first. It records failed photos, the identification method and extracted cell counts. Review results_normalized/summary.csv for exact matches, per-font counts and micro CER. For single-word images the exact error rate is the fraction of incorrect words. Predictions.csv includes per-cell errors. The pair command writes paired.csv showing new and recovered errors relative to the original renders. Keep the same checkpoints throughout the experiment. Use a fresh --output for another run. Optional raw comparison uses score without --normalize, then compare --folder $p.

If the QR cannot be read, visually check the printed footer against the packet. Copy the entire footer identifier including the packet and page into a CSV called manual.csv outside the photos directory. Use the exact relative path shown in checks.csv, with the following example format. Replace the example ID with the actual footer.

```csv
file,manual_id
daylight/IMG_1234.jpg,0123456789ab:P110
```

```powershell
python -m print_capture.pilots.photo_pilot score --folder $p --normalize --manual-ids "$p/manual.csv" --output "$p/reviewed"
```

For a single photo, export the original recovered samples after checking the overlay. Use a fresh output directory each time. Omit --manual-id for ordinary automatic recovery.

```powershell
python -m print_capture recover --manifest "$p/print_manifest.csv" --image "$p/photos/daylight/IMG_1234.jpg" --capture-type photo --manual-id "0123456789ab:P110" --output "$p/preview"
python -m print_capture recover --manifest "$p/print_manifest.csv" --image "$p/photos/daylight/IMG_1234.jpg" --capture-type photo --manual-id "0123456789ab:P110" --output "$p/export" --export
```

Manual identification still requires all four matching markers. Their IDs verify page number, not the unique packet. The operator must read the packet prefix on the physical sheet when the QR fails. A conflicting readable code blocks recovery. Recapture if the footer or markers are missing.

## Matched comparisons

Use n=140 on full character pages and n=56 on full word pages. The mixed sheet comparisons use n=36 and n=12 respectively. Sample IDs repeat across layouts within each task. Each common panel is balanced across the two fonts. The five word grids share 28 distinct IAST labels, with 88 across the largest page. They are original validation renders sampled across four IAST length ranges. Compare failures against the same original images to distinguish existing OCR errors from new capture errors. These small selected panels measure capture sensitivity, not overall model accuracy. Cells and repeated captures of the same entry are not independent examples.

## Reproduction

From the repository root, use a new destination. Requires the original character print manifest at archive/print_capture/full_characters/print_packet/print_manifest.csv, the CRNN Stage 2 split.csv and local rendered images.

```powershell
python -m print_capture.pilots.combined --folder outputs/print_capture/new_combined
python -m print_capture.pilots.photo_pilot simulate --folder outputs/print_capture/new_combined --normalize
```

The simulation extracts all cells and scores only the common panels. Real scoring processes all cells. Keep the exact print PDF and manifest backed up together because outputs/ is ignored by Git.

## Physical pilot follow-up

The 15 December WhatsApp captures are in photos/whatsapp under the combined packet. See field_test/report.md and field_test/files.csv. To reproduce the corrected score on the same files, choose a fresh output folder and use both local adjustments.

```powershell
$p = "archive/print_capture/combined_pilot"
python -m print_capture.pilots.photo_pilot score --folder $p --photos "$p/photos/whatsapp" --normalize --register --output "$p/recheck"
python -m print_capture.pilots.combined --folder $p --pair "$p/recheck"
```

Use --normalize --register for individual recover previews and exports on these centered grids. Local registration uses nearby ink positions to estimate displacement after page alignment. Scoring tolerates up to 2.5 points of marker residual only with a valid QR and flags captures above 2 points for review. Recovery for export retains the 2-point limit. P109 needs a new exposure for a reliable mixed-word comparison.
