# Balanced character collection

Use `outputs/photographed/characters/capture1/print.pdf` with the adjacent print_manifest.csv. Back up the packet together. Each generation has a unique packet ID. The outputs directory is ignored by Git.

Print all 16 sheets once on white A4, portrait, single-sided, actual size (100%). Check the large QR and four corner squares on the first sheet. The partially filled rows and final three bands are intentional. Take one sharp, straight-on photo per flat sheet. Keep all corners and the entire QR visible. Save original-resolution JPEG or PNG files directly under photos/ in the packet. Filenames are arbitrary. Aim for at least 2,400 pixels along the paper's long edge. Check P164 before leaving the print shop because it contains the smallest glyphs.

| PDF pages | Sheet IDs | Grid | Occupied cells |
|---|---|---|---:|
| 1–5 | P151–P155 | 10 × 14 | 700 |
| 6–11 | P156–P161 | 14 × 20 | 1,632 |
| 12–13 | P162–P163 | 14 × 20 | 540 |
| 14–15 | P164–P165 | 16 × 22 | 704 |
| 16 | P166 | Three bands | 48 + 70 + 44 |

Every page has equal numbers from both fonts. The 1,869 source entries have 1,859 distinct IAST strings. Use unit_id and font_id to identify each original. Keep packet, page_id and cell together to identify each print position. Every entry appears once per font, on different sheets, and at least once at medium size. This is an acquisition plan. It does not assign training or validation splits.

## Choosing sizes

The size allocator balances label length and five shape families derived from the source text. It uses a simulated 1,200-pixel-high page and estimates overlap between dark pixels before and after reduction, mild blur and enlargement. Small assignments require at least 20 estimated pixels on the shorter ink dimension, over 85% intersection over union, and a score above the bottom fifth of the corresponding font and family. These checks estimate detail loss. Confirm legibility on the physical prints. The initial_screen_before_balancing.csv file records the earlier rejected screening rule. Use print_manifest.csv for all final placements.

The review.csv file lists the 26 originals involved in 13 pairs of identical ink with different labels. These keep their original identities on the sheets and are restricted to medium or large cells. Export puts their rows in review_labels.csv. The approved Capture 1 training manifest includes these 26 rows with their review flags. Report results on all crops and on the unambiguous subset separately. No source label has been changed.

## Recovering a photograph

Use the project Python environment with OpenCV ArUco support, Pillow, NumPy, ReportLab and pypdfium2. Use a unique output folder per capture. Inspect the overlay before export. The optional --manual-id takes the exact packet and page identifier from the footer if the QR is unreadable. Four matching markers remain mandatory.

```powershell
$p = "outputs/photographed/characters/capture1"
python -m print_capture recover --manifest "$p/print_manifest.csv" --image "$p/photos/example.jpg" --capture-type photo --register --normalize --output "$p/preview_example"
python -m print_capture recover --manifest "$p/print_manifest.csv" --image "$p/photos/example.jpg" --capture-type photo --register --normalize --export --output "$p/export_example"
```

Use the actual photo filename in place of example.jpg. For a fresh packet use SciPy with scipy.optimize.milp support and run `python -m print_capture.characters --output outputs/print_capture/new_characters`. Never replace a printed packet. Generation checks original metadata and annotations against the vocabulary, verifies each embedded image byte-for-byte after decoding, checks coordinates, and simulates alignment and cropping. The checks.csv correlation is an image similarity diagnostic, not OCR accuracy. The earlier pilot scorer assumes repeated panels and is unsuitable for this unique sample layout.
