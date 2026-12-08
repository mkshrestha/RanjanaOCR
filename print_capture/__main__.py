"""Create A4 glyph sheets and recover labeled crops from scans or photos."""

import argparse
import csv
import json
import tempfile
import uuid
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

WIDTH, HEIGHT = A4
COLS, ROWS = 6, 8
CELLS = COLS * ROWS
GRID = (34, 80, WIDTH - 34, HEIGHT - 57)
MARKER_SIZE = 25
MARKERS = ((28, 29), (WIDTH - 53, 29), (WIDTH - 53, HEIGHT - 53), (28, HEIGHT - 53))
QR_X, QR_Y, QR_SIZE = WIDTH - 129, 10, 64
QR_REGIONS = ((QR_X, QR_Y, QR_SIZE), (WIDTH - 104, 15, 39))
SCALE = 4
DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def box(index, inset=0):
    left, top, right, bottom = GRID
    w, h = (right - left) / COLS, (bottom - top) / ROWS
    row, col = divmod(index, COLS)
    x, y = left + col * w, top + row * h
    return x + inset, y + inset, x + w - inset, y + h - inset


def draw_image(pdf, image, x, y, w, h):
    pdf.drawImage(ImageReader(image), x, HEIGHT - y - h, width=w, height=h)


def originals(root, limit):
    groups = defaultdict(dict)
    with (root / "datasets/metadata/metadata.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["unit_type"] == "character" and row["augmentation_type"] == "original":
                views = groups[row["unit_id"]]
                if row["font_id"] in views:
                    raise ValueError(f"Duplicate original for {row['unit_id']} / {row['font_id']}")
                views[row["font_id"]] = row
    units = sorted(groups)
    if not units:
        raise ValueError("No rendered character originals found")
    if limit and len(units) > limit:
        units = [units[index] for index in np.linspace(0, len(units) - 1, limit, dtype=int)]
    fonts = sorted({font for unit in units for font in groups[unit]})
    if len(fonts) != 2 or any(sorted(groups[unit]) != fonts for unit in units):
        raise ValueError("Each selected character must have originals in the same two fonts")
    for unit in units:
        for font in fonts:
            row = groups[unit][font]
            path = row["original_archive_path"]
            with Image.open(root / path) as image:
                glyph = image.convert("L")
            bounds = ImageOps.invert(glyph).point(lambda p: 255 if p > 32 else 0).getbbox()
            if not bounds:
                raise ValueError(f"Blank original: {path}")
            yield row, glyph


def prepare(args):
    root = args.project_root.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new sheet output directory: {output}")
    if args.limit_units < 0:
        raise ValueError("--limit-units must be nonnegative (0 means all)")
    samples = list(originals(root, args.limit_units))
    pages = (len(samples) + CELLS - 1) // CELLS
    if pages > 250:
        raise ValueError("One packet can contain at most 250 sheets")
    x1, y1, x2, y2 = box(0, inset=6)
    size = min((x2-x1) / max(g.width for _, g in samples),
               (y2-y1) / max(g.height for _, g in samples))
    packet = uuid.uuid4().hex[:12]
    manifest = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as working:
        staging = Path(working) / "packet"
        staging.mkdir()
        pdf = canvas.Canvas(str(staging / "character_sheets.pdf"), pagesize=A4)
        pdf.setTitle("Ranjana character capture sheets")
        for page in range(pages):
            page_id = f"P{page+1:03d}"
            key = f"RC1:{packet}:{page_id}"
            for corner, (x, y) in enumerate(MARKERS):
                marker = cv2.aruco.generateImageMarker(DICTIONARY, page * 4 + corner, 140)
                draw_image(pdf, Image.fromarray(marker), x, y, MARKER_SIZE, MARKER_SIZE)
            qr = cv2.QRCodeEncoder_create().encode(key)
            qr = np.pad(qr, 4, constant_values=255)
            draw_image(pdf, Image.fromarray(qr), QR_X, QR_Y, QR_SIZE, QR_SIZE)
            pdf.setFont("Helvetica-Bold", 13)
            pdf.drawString(74, HEIGHT - 32, "Ranjana character capture")
            pdf.setFont("Helvetica", 9)
            pdf.drawString(74, HEIGHT - 48, f"{page_id} / {pages:03d}    Packet {packet}")
            pdf.drawCentredString(WIDTH / 2, 35, "Print at actual size  |  Capture the entire sheet flat")
            for cell in range(CELLS):
                x1, y1, x2, y2 = box(cell)
                pdf.setStrokeGray(0.72)
                pdf.setLineWidth(0.35)
                pdf.rect(x1, HEIGHT-y2, x2-x1, y2-y1)
            for cell, (row, glyph) in enumerate(samples[page*CELLS:(page+1)*CELLS]):
                x1, y1, x2, y2 = box(cell)
                w, h = glyph.width * size, glyph.height * size
                left, top = (x1+x2-w)/2, (y1+y2-h)/2
                draw_image(pdf, glyph, left, top, w, h)
                manifest.append({
                    "packet": packet, "page_id": page_id, "cell": cell + 1,
                    "row": cell // COLS + 1, "column": cell % COLS + 1,
                    "unit_id": row["unit_id"], "font_id": row["font_id"],
                    "label": row["iast_text"], "original_image": row["original_archive_path"],
                    "canvas_x_pt": f"{left:.6f}", "canvas_y_pt": f"{top:.6f}",
                    "canvas_width_pt": f"{w:.6f}", "canvas_height_pt": f"{h:.6f}",
                    "canvas_width_px": glyph.width, "canvas_height_px": glyph.height,
                })
            pdf.showPage()
        pdf.save()
        write_csv(staging / "print_manifest.csv", manifest)
        staging.rename(output)
    print(f"Saved {pages} A4 sheet(s), {len(manifest)} glyphs: {output}")


def align(image):
    corners, ids, _ = cv2.aruco.ArucoDetector(DICTIONARY).detectMarkers(image)
    ids = [] if ids is None else ids.flatten().tolist()
    if len(ids) != 4 or sorted(ids) != list(range(min(ids)//4*4, min(ids)//4*4+4)):
        raise ValueError(f"Expected four distinct corner markers from one page; detected {ids}")
    page = min(ids) // 4
    target = []
    for marker_id in ids:
        x, y = MARKERS[marker_id % 4]
        s = MARKER_SIZE
        target += [(x, y), (x+s, y), (x+s, y+s), (x, y+s)]
    source = np.concatenate(corners).reshape(-1, 2)
    target = np.asarray(target, dtype=np.float32) * SCALE
    transform, _ = cv2.findHomography(source, target)
    if transform is None:
        raise ValueError("Could not align page markers")
    error = np.linalg.norm(cv2.perspectiveTransform(source[None], transform)[0]-target, axis=1)
    if error.max() > 2 * SCALE:
        raise ValueError("Page markers disagree. Recapture with the paper flat and all corners visible")
    aligned = cv2.warpPerspective(image, transform, (round(WIDTH*SCALE), round(HEIGHT*SCALE)),
                                  borderValue=(255, 255, 255))
    return aligned, f"P{page+1:03d}", transform


def pixels(bounds):
    return tuple(round(value * SCALE) for value in bounds)


def qr_regions(aligned, margin=0):
    for x, y, size in QR_REGIONS:
        x1, y1, x2, y2 = pixels((x-margin, y-margin, x+size+margin, y+size+margin))
        yield aligned[y1:y2, x1:x2].copy()


def decode_page_qr(aligned):
    detector = cv2.QRCodeDetector()
    for region in qr_regions(aligned):
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        for scale in (1, 3, 2):
            sampled = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            try:
                key, _, _ = detector.detectAndDecode(sampled)
            except cv2.error:
                continue
            if key:
                return key
    return ""


def decode_photo_qr(capture, aligned):
    """Optionally retry QR decoding at the original capture resolution."""
    try:
        import zxingcpp
    except ImportError:
        return ""

    rgb = cv2.cvtColor(capture, cv2.COLOR_BGR2RGB)
    for region in (rgb, *qr_regions(aligned, margin=4)):
        for image in (region, *cv2.split(region)):
            codes = zxingcpp.read_barcodes(image, formats=zxingcpp.BarcodeFormat.QRCode)
            sheet_keys = {code.text for code in codes if code.text.startswith("RC1:")}
            if sheet_keys:
                return next(iter(sheet_keys)) if len(sheet_keys) == 1 else ""
    return ""


def crop_cell(row, cell, capture, aligned, inverse):
    """Restore the printed canvas using its position and original pixel dimensions."""
    cell_box = box(cell - 1, inset=5)
    if "canvas_x_pt" in row:
        x, y, w, h = (float(row[f"canvas_{key}_pt"]) for key in ("x", "y", "width", "height"))
        width, height = (int(row[f"canvas_{key}_px"]) for key in ("width", "height"))
        left, top, right, bottom = cell_box
        if not (w > 0 and h > 0 and 0 < width <= 4096 and 0 < height <= 4096
                and left <= x < x+w <= right and top <= y < y+h <= bottom):
            raise ValueError(f"Invalid printed canvas for cell {cell}")
        bounds = (x, y, x+w, y+h)
    else:
        bounds = cell_box

    x1, y1, x2, y2 = pixels(bounds)
    outline = np.float32([[tuple(SCALE * v for v in point) for point in (
        (bounds[0], bounds[1]), (bounds[2], bounds[1]),
        (bounds[2], bounds[3]), (bounds[0], bounds[3]))]])
    raw = cv2.perspectiveTransform(outline, inverse)[0]
    if ((raw < 0).any() or (raw[:, 0] >= capture.shape[1]).any()
            or (raw[:, 1] >= capture.shape[0]).any()):
        raise ValueError(f"Cell {cell} falls outside the capture")
    if "canvas_x_pt" not in row:
        return aligned[y1:y2, x1:x2], (x1, y1, x2, y2)

    sx, sy = w * SCALE / width, h * SCALE / height
    canvas_to_page = np.array([
        [sx, 0, x * SCALE + (sx - 1) / 2],
        [0, sy, y * SCALE + (sy - 1) / 2],
        [0, 0, 1],
    ])
    crop = cv2.warpPerspective(
        capture, inverse @ canvas_to_page, (width, height),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderValue=(255, 255, 255),
    )
    return crop, (x1, y1, x2, y2)


def recover(args):
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new capture output directory: {output}")
    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    with Image.open(args.image) as image:
        capture = np.array(ImageOps.exif_transpose(image).convert("RGB"))
    capture = cv2.cvtColor(capture, cv2.COLOR_RGB2BGR)
    aligned, page, transform = align(capture)
    rows = [row for row in manifest if row["page_id"] == page]
    if not rows or len({row["packet"] for row in manifest}) != 1:
        raise ValueError(f"{page} is missing or the manifest mixes packets")
    key = decode_page_qr(aligned) or decode_photo_qr(capture, aligned)
    if key != f"RC1:{rows[0]['packet']}:{page}":
        raise ValueError("Page QR is unreadable or does not match the manifest")
    cells = [int(row["cell"]) for row in rows]
    if len(set(cells)) != len(cells) or any(not 1 <= cell <= CELLS for cell in cells):
        raise ValueError("Invalid or duplicate manifest cells")
    if any((int(row["row"]), int(row["column"])) != ((cell - 1) // COLS + 1, (cell - 1) % COLS + 1)
           for cell, row in zip(cells, rows)):
        raise ValueError("Manifest row or column disagrees with the cell number")
    preview = aligned.copy()
    crops = []
    warnings = []
    inverse = np.linalg.inv(transform)
    for cell, row in zip(cells, rows):
        crop, (x1, y1, x2, y2) = crop_cell(row, cell, capture, aligned, inverse)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        flagged = np.count_nonzero(gray < 120) < 30
        if flagged:
            warnings.append(cell)
        color = (30, 50, 230) if flagged else (160, 108, 0)
        cv2.rectangle(preview, (x1,y1), (x2,y2), color, 2)
        cv2.putText(preview, str(cell), (x1+7,y1+20), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 1)
        crops.append((row, crop))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as working:
        staging = Path(working) / "capture"
        staging.mkdir()
        save_png(staging / "overlay.png", preview)
        report = {"page_id": page, "packet": rows[0]["packet"], "capture": str(args.image.resolve()),
                  "capture_type": args.capture_type, "cells": len(rows), "flagged_cells": warnings}
        (staging / "capture_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if args.export and not warnings:
            (staging / "crops").mkdir()
            labels = []
            for row, crop in crops:
                name = f"{page}_r{int(row['row']):02d}_c{int(row['column']):02d}.png"
                path = f"crops/{name}"
                save_png(staging / path, crop)
                labels.append({"image_path": path, "label": row["label"],
                               **{k: v for k, v in row.items() if k != "label"},
                               "capture_type": args.capture_type})
            write_csv(staging / "scan_labels.csv", labels)
        staging.rename(output)
    if warnings:
        raise ValueError(f"Possible blank cells {warnings}. Inspect {output / 'overlay.png'} and recapture")
    print(f"{'Exported' if args.export else 'Previewed'} {len(rows)} cells from {page}: {output}")


def save_png(path, image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Could not encode {path}")
    path.write_bytes(encoded.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sheets = commands.add_parser("prepare")
    sheets.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    sheets.add_argument("--output", type=Path, required=True)
    sheets.add_argument("--limit-units", type=int, default=24, help="0 includes the full character inventory")
    sheets.set_defaults(run=prepare)
    capture = commands.add_parser("recover")
    capture.add_argument("--manifest", type=Path, required=True)
    capture.add_argument("--image", type=Path, required=True)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--capture-type", choices=("scan", "photo"), default="scan")
    capture.add_argument("--export", action="store_true", help="Export crops and labels after reviewing a preview")
    capture.set_defaults(run=recover)
    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError, KeyError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
