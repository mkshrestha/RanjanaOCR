"""Prepare a photo-first character trial, simulate captures, or score real photographs."""
import argparse
import csv
import math
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageOps
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from .density import DEFAULT, GRIDS, SOURCE, band, header, panel
from ..__main__ import align, crop_cell, decode_page_qr, decode_photo_qr, verify_identity, write_csv
from ..reader import reader
from ..registration import normalize_paper

OUT = DEFAULT.parent / "photo_pilot"
LAYOUTS = dict(enumerate(GRIDS, 1)) | {8: (13, 18), 9: (15, 21)}
ORDER = [7, 3, 8, 4, 9, 2, 5, 6, 1]
CONDITIONS = ("daylight", "side_shadow", "tilt", "indoor", "patterned")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def prepare(folder, pilot, source):
    samples, total = panel(source)
    previous = read_rows(pilot / "print_manifest.csv")
    packet, = {r["packet"] for r in previous}
    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    dedicated = BytesIO()
    pdf = canvas.Canvas(dedicated, pagesize=A4)
    pdf.setTitle("Ranjana | Phone capture trial")
    for page in ORDER[1:]:
        cols, height = LAYOUTS[page]
        n = cols * height
        header(pdf, packet, page, f"Ranjana   /   {cols} x {height}",
               f"{n} cells per page     |     {math.ceil(total/n)} sheets for both fonts     |     Phone capture trial")
        band(pdf, packet, page, cols, height, height, 0, 1, samples, rows)
        pdf.showPage()
    pdf.save()
    # Reuse existing IDs only when all cell positions and labels still match.
    old = [r for r in previous if r["page_id"] != "P007"]
    rebuilt = [{k: str(v) for k,v in r.items()} for r in rows if int(r["page_id"][1:]) <= 6]
    if old != sorted(rebuilt, key=lambda r:r["page_id"]):
        raise ValueError("Original packet changed. Generate a fresh density pilot.")
    mixed = [r for r in previous if r["page_id"] == "P007"]
    with pdfium.PdfDocument.new() as doc:
        dedicated.seek(0)
        for src in (pilot / "print_one_page.pdf", dedicated):
            with pdfium.PdfDocument(src) as pages:
                doc.import_pages(pages)
        doc.save(folder / "print.pdf")
    write_csv(folder / "print_manifest.csv", mixed + rows)
    for condition in CONDITIONS:
        (folder / "photos" / condition).mkdir(parents=True)


def simulated(page):
    gray = np.asarray(page.render(scale=300/72).to_pil().convert("L"))
    h,w = gray.shape
    yield "pdf", cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    src = np.float32([[0,0],[w,0],[w,h],[0,h]])
    straight = [[100,80],[1800,80],[1800,2485],[100,2485]]
    angled = [[215,70],[1680,165],[1860,2410],[45,2510]]
    def project(points):
        return cv2.warpPerspective(gray, cv2.getPerspectiveTransform(src,np.float32(points)),
                                   (1900,2560), borderValue=90)
    base = project(straight)
    y,x = np.ogrid[:2560,:1900]
    for condition in (*CONDITIONS, "low_resolution", "blur"):
        img = base
        if condition == "tilt":
            img = project(angled)
        elif condition == "side_shadow":
            img = (base * (.44 + .56*np.clip((x + .35*y - 700)/850,0,1))).astype("uint8")
        elif condition == "patterned":
            outside = (x < 98) | (x > 1802) | (y < 78) | (y > 2487)
            img = np.where(outside, 40+160*((x//30+y//30)%2), base).astype("uint8")
        elif condition == "indoor":
            img = np.clip(base*.58 + np.random.default_rng(42).normal(0,6,base.shape),0,255).astype("uint8")
        elif condition == "low_resolution":
            img = cv2.resize(base,(950,1280),interpolation=cv2.INTER_AREA)
        img = cv2.GaussianBlur(img,(0,0),1.6 if condition=="blur" else .7)
        yield condition, cv2.imdecode(cv2.imencode(".jpg",img,[cv2.IMWRITE_JPEG_QUALITY,85])[1],1)


def inputs(folder, photos, order=ORDER):
    if photos is None:
        with pdfium.PdfDocument(folder / "print.pdf") as doc:
            if len(doc)!=len(order):
                raise ValueError("PDF and manifest page counts differ")
            for i, number in enumerate(order):
                for condition,img in simulated(doc[i]):
                    yield condition, str(i+1), f"P{number:03}", img
    else:
        for path in sorted(photos.rglob("*")):
            if not path.is_file():
                continue
            try:
                with Image.open(path) as im:
                    img = cv2.cvtColor(np.asarray(ImageOps.exif_transpose(im).convert("RGB")),cv2.COLOR_RGB2BGR)
            except (OSError, ValueError):
                img = None
            yield path.parent.name, str(path.relative_to(photos)), "", img


def score(folder, photos, output, normalized=False, manual_ids=None, register=False):
    from document_ocr.evaluate import distance
    pages = defaultdict(list)
    manifest = read_rows(folder / "print_manifest.csv")
    packet, = {r["packet"] for r in manifest}
    for row in manifest:
        pages[row["page_id"]].append(row)
    readers = {}
    order = [int(p[1:]) for p in pages]
    checks, results, summary = [], [], []
    for condition, name, expected, img in inputs(folder, photos, order):
        if not checks:
            output.mkdir(parents=True, exist_ok=False)
        check = dict(condition=condition, file=name, page=expected, status="ok", cells=0, identification="")
        if register:
            check["median_shift_px"] = ""
        checks.append(check)
        try:
            if img is None:
                raise ValueError("Unreadable file. Use JPEG or PNG.")
            try:
                aligned, page, matrix = align(img)
                review = False
            except ValueError:
                # Scoring only. Never export training crops from this fallback.
                aligned, page, matrix = align(img, max_error_pt=2.5)
                review = True
            check["page"] = page
            if page not in pages or (expected and expected!=page):
                raise ValueError("Wrong sheet")
            manual = (manual_ids or {}).get(Path(name).as_posix())
            check["identification"] = verify_identity(img, aligned, packet, page, None if review else manual)
            if review:
                check["status"] = "review geometry"
            kind = pages[page][0].get("unit_type","character")
            anchors, common = {"character":(36,140),"word":(12,56)}[kind]
            mixed = pages[page][0].get("mixed")=="1" or page=="P007"
            inverse = np.linalg.inv(matrix)
            chosen, images = [], []
            if register:
                from ..registration import offsets, translated
                shifts = offsets(aligned,pages[page])
                check["median_shift_px"] = round(float(np.median(np.linalg.norm(shifts,axis=1))),2)
            for i,row in enumerate(pages[page]):
                mapping = translated(inverse,shifts[i]) if register else inverse
                crop, _ = crop_cell(row, int(row["cell"]), img, aligned, mapping)
                check["cells"] += 1
                if photos is None and int(row["sample"]) > (anchors if mixed else common):
                    continue
                chosen.append(row)
                images.append(Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)))
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            check["status"] = str(exc)
            print(name, condition, exc, flush=True)
            write_csv(output/"checks.csv",checks)
            continue
        if normalized:
            images = [normalize_paper(im,row) for im,row in zip(images,chosen,strict=True)]
        groups = defaultdict(list)
        if kind not in readers:
            readers[kind] = reader("stage2_words" if kind=="word" else "stage1_characters")
        predict = readers[kind]
        for row, text in zip(chosen, predict(images), strict=True):
            grid = row["grid_cols"]+"x"+row["grid_rows"]
            result = dict(condition=condition, file=name, page=page, grid=grid, normalized=normalized, unit_type=kind,
                          cell=row["cell"], sample=int(row["sample"]), font=row["font_id"],
                          label=row["label"], prediction=text, edits=distance(row["label"],text))
            results.append(result)
            groups[grid].append(result)
        for grid, group in groups.items():
            for n in sorted({anchors, min(common,len(group)),len(group)}):
                part = [v for v in group if v["sample"]<=n]
                if sorted(v["sample"] for v in part)!=list(range(1,n+1)):
                    raise ValueError("Incomplete matched panel")
                correct = sum(v["edits"]==0 for v in part)
                summary.append(dict(condition=condition,file=name,page=page,grid=grid,n=n,normalized=normalized,
                    unit_type=kind, error_rate=round(1-correct/n,6),
                    correct=correct,exact=round(correct/n,6),
                    micro_cer=round(sum(v["edits"] for v in part)/sum(len(v["label"]) for v in part),6),
                    **{font:sum(v["edits"]==0 and v["font"]==font for v in part) for font in ("F001","F002")}))
        print(page,condition,correct,n,flush=True)
        write_csv(output/"checks.csv",checks)
        write_csv(output/"summary.csv",summary)
    if results:
        write_csv(output/"predictions.csv",results)
    if not checks:
        raise ValueError("No files found in photos folder")
    print("Passed",sum(c["status"]=="ok" for c in checks),"of",len(checks),"captures.",
          sum(c["status"]=="review geometry" for c in checks),"need geometry review. See",output)


def compare(folder, prefix):
    """Pair identical files and panels. Retain failed captures in the checks tables."""
    base = folder / prefix
    corrected = folder / (prefix+"_normalized")
    def index(path):
        rows = read_rows(path / "summary.csv")
        mapping = {(r["condition"], r["file"], r["page"], r["grid"], r["n"]): r for r in rows}
        if len(mapping)!=len(rows):
            raise ValueError("Duplicate captures in summary")
        return mapping
    raw, adjusted = index(base), index(corrected)
    if raw.keys()!=adjusted.keys():
        raise ValueError("Capture lists differ. Inspect both checks.csv files.")
    comparison = []
    for key, r in raw.items():
        a = adjusted[key]
        comparison.append(dict(zip(("condition","file","page","grid","n"),key),
            correct=r["correct"], corrected=a["correct"],
            change=int(a["correct"])-int(r["correct"]), micro_cer=r["micro_cer"],
            corrected_micro_cer=a["micro_cer"]))
    write_csv(folder/(prefix+"_comparison.csv"),comparison)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","simulate","score","compare"])
    parser.add_argument("--folder",type=Path,default=OUT)
    parser.add_argument("--pilot",type=Path,default=DEFAULT)
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--photos",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--manual-ids", type=Path, help="CSV with file,manual_id copied from footers")
    parser.add_argument("--normalize", action="store_true", help="Apply local paper brightness correction")
    parser.add_argument("--register", action="store_true", help="Correct local displacement on centered grid sheets")
    args = parser.parse_args()
    if args.action=="prepare":
        prepare(args.folder,args.pilot,args.source)
    elif args.action=="compare":
        compare(args.folder, "results")
    else:
        real = args.action=="score"
        name = ("results" if real else "simulation") + ("_normalized" if args.normalize else "")
        manual = {}
        if args.manual_ids:
            if not real:
                parser.error("Manual IDs are allowed only for score")
            for row in read_rows(args.manual_ids):
                key = Path(row["file"]).as_posix()
                if key in manual:
                    parser.error("Duplicate manual file entry")
                manual[key] = row["manual_id"]
        score(args.folder,(args.photos or args.folder/"photos") if real else None,
              args.output or args.folder/(name+("_registered" if args.register else "")), args.normalize, manual, args.register)
