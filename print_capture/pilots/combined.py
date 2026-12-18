"""Generate the combined A4 character and word phone trial."""
import argparse
import csv
import math
import random
import uuid
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from ..__main__ import GRID, HEIGHT, write_csv
from .density import ROOT, SOURCE, band, header, panel
from .photo_pilot import CONDITIONS, read_rows

OUT = ROOT / "archive/print_capture/combined_pilot"
CHARACTERS = [(10,14),(12,16),(13,18),(14,20),(15,21),(16,22),(18,25)]
WORDS = [(4,14),(5,16),(6,18),(7,20),(8,22)]


def word_panel():
    pairs = defaultdict(dict)
    with (ROOT/"outputs/crnn/stage2_words/split.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            path = Path(row["image_path"])
            if row["split"] != "validation" or not path.name.endswith("_ORIGINAL.png"):
                continue
            unit, font, _ = path.stem.split("_")
            pairs[unit][font] = dict(unit_id=unit, font_id=font, label=row["label"],
                                   original_image=path.as_posix())
    # Cycle through length quartiles so even the smallest grid spans the distribution.
    ids = sorted(pairs, key=lambda u: (len(pairs[u]["F001"]["label"]),u))
    rng = random.Random(42)
    bins = [ids[i*len(ids)//4:(i+1)*len(ids)//4] for i in range(4)]
    for group in bins:
        rng.shuffle(group)
    samples, seen = [], set()
    for group in zip(*bins):
        for unit in group:
            pair = pairs[unit]
            if set(pair) != {"F001","F002"} or pair["F001"]["label"] != pair["F002"]["label"]:
                raise ValueError(f"Invalid font pair {unit}")
            label = pair["F001"]["label"]
            if label in seen:
                continue
            seen.add(label)
            for font in ("F001","F002"):
                row = pair[font]
                with Image.open(ROOT/row["original_image"]) as image:
                    glyph = image.convert("L")
                l,t,r,b = ImageOps.invert(glyph).point(lambda p: 255 if p>32 else 0).getbbox()
                trim = max(l-4,0), max(t-4,0), min(r+4,glyph.width), min(b+4,glyph.height)
                samples.append((row,glyph,trim,b-t))
            if len(samples) == max(c*r for c,r in WORDS):
                return samples
    raise ValueError("Insufficient paired validation words")


def prepare(folder):
    chars, _ = panel(SOURCE)
    words = word_panel()
    folder.mkdir(parents=True, exist_ok=False)
    packet = uuid.uuid4().hex[:12]
    manifest = []
    pdf = canvas.Canvas(str(folder/"print.pdf"),pagesize=A4)
    pdf.setTitle("Ranjana | Characters and words | Phone capture pilot")
    page = 100
    for kind, samples, grids, anchors in (
        ("character",chars,CHARACTERS,36), ("word",words,WORDS,12)
    ):
        mixed = [grids[i] for i in (0,1,3,5,6)] if kind=="character" else grids
        for layout in [None,*grids]:
            page += 1
            title = f"{layout[0]} x {layout[1]}" if layout else "Mixed sizes"
            caption = (f"{math.prod(layout)} cells   /   Both fonts" if layout else
                       f"Same {anchors//2} entries in both fonts across five bands, plus fillers")
            header(pdf, packet, page, f"Ranjana   /   {kind.title()}s   /   {title}",
                   f"Sheet {page-100:02}     |     {caption}", large=True)
            offset, first = 0., 1
            start = len(manifest)
            for cols, rows in ([layout] if layout else mixed):
                count = rows if layout else math.ceil(anchors/cols)
                if not layout:
                    pdf.setFont("Helvetica-Bold",9)
                    pdf.drawString(GRID[0], HEIGHT-GRID[1]-offset-11,
                                   f"{cols} x {rows}     /     {cols*rows} per A4")
                    offset += 17
                band(pdf,packet,page,cols,rows,count,offset,first,samples,manifest)
                first += cols*count
                offset += (GRID[3]-GRID[1])*count/rows + 3
            if offset-3 > GRID[3]-GRID[1]+.001:
                raise ValueError("Bands exceed printable area")
            for r in manifest[start:]:
                r.update(unit_type=kind, mixed=int(not layout))
            pdf.showPage()
    pdf.save()
    write_csv(folder/"print_manifest.csv", manifest)
    for condition in CONDITIONS:
        (folder/"photos"/condition).mkdir(parents=True)
    print(packet, len(manifest), folder)


def paired_report(folder, scores):
    """Separate new recognition errors from mistakes already present on originals."""
    if not (folder/"originals.csv").exists():
        from ..reader import reader
        manifest = read_rows(folder/"print_manifest.csv")
        baseline = []
        for task,stage in (("character","stage1_characters"),("word","stage2_words")):
            samples = {r["sample"]:r for r in manifest if r["unit_type"]==task}
            images = []
            for r in samples.values():
                with Image.open(ROOT/r["original_image"]) as im:
                    images.append(im.convert("L"))
            for r,text in zip(samples.values(),reader(stage)(images),strict=True):
                baseline.append(dict(unit_type=task,sample=r["sample"],font=r["font_id"],
                                     label=r["label"],prediction=text))
        write_csv(folder/"originals.csv",baseline)
    originals = {(r["unit_type"],r["sample"]):r for r in read_rows(folder/"originals.csv")}
    groups = defaultdict(list)
    for row in read_rows(scores/"predictions.csv"):
        kind = row["unit_type"]
        key = (row["condition"],row["file"],row["page"],kind,row["grid"])
        if int(row["sample"]) <= (140 if kind=="character" else 56):
            groups[key].append(row)
    results = []
    for key,group in groups.items():
        condition,file,page,kind,grid = key
        limit = {"P101":36, "P109":12}.get(page, 140 if kind=="character" else 56)
        group = [r for r in group if int(r["sample"])<=limit]
        if sorted(int(r["sample"]) for r in group)!=list(range(1,limit+1)):
            raise ValueError("Missing or duplicate sample")
        original_correct = new_errors = recovered = 0
        for r in group:
            original = originals[kind,r["sample"]]
            if any(original[k]!=r[k] for k in ("font","label")):
                raise ValueError("Original and sheet disagree")
            before = original["label"]==original["prediction"]
            after = r["label"]==r["prediction"]
            original_correct += before
            new_errors += before and not after
            recovered += after and not before
        results.append(dict(condition=condition,file=file,page=page,unit_type=kind,grid=grid,
                            n=limit,original_correct=original_correct,new_errors=new_errors,
                            recovered=recovered,correct=original_correct-new_errors+recovered))
    write_csv(scores/"paired.csv",results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=OUT)
    parser.add_argument("--pair",type=Path,help="Compare a score folder with saved originals.csv")
    args = parser.parse_args()
    if args.pair:
        paired_report(args.folder,args.pair)
    else:
        prepare(args.folder)
