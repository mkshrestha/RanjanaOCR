# Print and recapture Ranjana characters and words

**Current character collection** — Use the [balanced packet](CHARACTERS.md) in `outputs/photographed/characters/capture1/`. The [combined pilot](pilots/COMBINED.md), [character pilot](pilots/PHOTO_PILOT.md) and [legacy printing instructions](pilots/LEGACY.md) describe earlier packets.

**Later document experiment** — Discuss pages containing large headings, subheadings, smaller body text, footnotes and varying line spacing. Measure line detection, word separation and reading order separately from recognition on correctly cropped words. Include real phone captures without grid coordinates. Keep these pages separate from the collection used for tuning.

This module produces A4 sheets from the clean character originals and recovers labeled PNG crops from a scan or photo. Run the commands from the repository root.

Install the capture dependencies in your Python environment. The module uses the renderer's OpenCV, Pillow, and NumPy plus ReportLab.

```powershell
python -m pip install "opencv-python-headless>=4.9" Pillow numpy reportlab
```


## Capture 1

See [photographic training](../research/B_photographed/README.md) for the training package, the selection of all 3,738 crops and the separate validation plan. The per-page review lists are diagnostic. Keep both sets of rows when reproducing the full training collection.

Use the refined crops. The first pass is stored in [capture1_first_pass.zip](../archive/print_capture/capture1_first_pass.zip). Extract it into the capture1 folder only to repeat the first pass. Baseline predictions remain available without extraction.

The older [78-page job and density trials](pilots/LEGACY.md) are archived.

## Balanced word collection

Use only `outputs/photographed/words/balanced/`. Each batch pairs a print.pdf with its own print_manifest.csv. Keep both files and back up the directory. The 13 packet IDs are specific to this run. Page numbers and corner markers restart in each packet. Never use a page number alone to label a photo.

| Size | Grid | Train images | Validation images | Train sheets | Validation sheets |
|---|---|---:|---:|---:|---:|
| Large | 5 × 16 | 18,000 | 2,000 | 225 | 25 |
| Medium | 6 × 18 | 54,000 | 6,000 | 500 | 56 |
| Small | 7 × 20 | 18,000 | 2,000 | 129 | 15 |

Each split has the same size proportions and equal font counts within each size. Each word ID gets at least one medium view. The two fonts may be on different pages. Use the manifest for every cell. Some last pages deliberately have unused space.

### Before bulk printing

Print page 1 of train_large_01, train_medium_01 and train_small_01 at actual size, single-sided on A4. Photograph all four markers and the QR in one frame at original phone resolution. Keep photos grouped by batch. For a preview, substitute the corresponding folder and photo path and use a fresh review directory.

```powershell
$b = "outputs/photographed/words/balanced/train_small_01"
python -m print_capture recover --manifest "$b/print_manifest.csv" --image "photo.jpg" --capture-type photo --register --normalize --output "$b/review/P001"
```

If QR decoding fails, check the footer manually. Marker IDs repeat across packets, so a manual entry needs independent confirmation of the printed packet. Check the preview and labels before export. If the three photos pass, keep them and skip those pages in the bulk job.

### Allocation and checks

The frozen rendered split contains 45,000 train and 5,000 validation IDs. Preserve both fonts, all flagged cases and the original split. Use the shared_label, shared_ink and ambiguous_ink flags for sensitivity analysis. Training and validation IDs are disjoint, but some IAST labels and ink patterns overlap. Use the separate source_review.csv to inspect likely dotted circles and initial combining marks. It is a heuristic, not a linguistic audit.

The small-grid screen simulates a 1,200-pixel-high page with blur. If either font falls below 25 pixels on the shorter ink dimension or 0.91 binary ink intersection-over-union, both stay out of small. Shared labels, shared ink and ambiguous ink receive the same protection. These thresholds are engineering choices. The large grid prioritizes fragile examples while retaining random variety. Small views are sampled across label lengths and virama counts among eligible IDs. Neither split uses model predictions for allocation.

To reproduce on a fresh copy with original PNGs, vocabulary and CRNN split, run these modules in order with the capture dependencies and pypdfium2 installed. Preserve any printed set before regeneration.

```powershell
python -m print_capture.word_quality
python -m print_capture.allocate_words
python -m print_capture.words
python -m print_capture.verify_words
python -m print_capture.review_words
```

Check verified.csv against index.csv before printing. The PDF audit compares every cell with the original trimmed raster and checks geometry, IDs, fonts, split, coverage, packet QR and corners. Physical capture still needs a separate check.
