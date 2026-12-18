"""Produce a matched A4 density pilot using an existing full character manifest."""
import argparse
import csv
import math
import random
import uuid
from pathlib import Path

from PIL import Image, ImageOps
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from ..__main__ import GRID, HEIGHT, write_csv

from ..layout import ROOT, GRIDS, SEED, band, header
DEFAULT = ROOT / "archive/print_capture/density_pilot"
SOURCE = ROOT / "archive/print_capture/full_characters/print_packet/print_manifest.csv"


def panel(source):
    with source.open(encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f))
    groups = {}
    for row in all_rows:
        groups.setdefault(row["unit_id"], []).append(row)
    if any(sorted(r["font_id"] for r in pair) != ["F001","F002"] for pair in groups.values()):
        raise ValueError("Expected paired originals for every unit.")
    # Include vowel signs, halant and complex conjuncts in the physical pilot.
    labels = "ka kā ki kī ku kū kṛ kai kau kaṃ kaḥ kã k jña kṣa tka śra jñja".split()
    ids = list(groups)
    random.Random(SEED).shuffle(ids)
    anchors = [next(i for i in ids if groups[i][0]["label"] == label) for label in labels]
    chosen = anchors + [i for i in ids if i not in anchors]
    samples = []
    for unit in chosen[:225]:
        for row in sorted(groups[unit], key=lambda r:r["font_id"]):
            with Image.open(ROOT / row["original_image"]) as im:
                glyph = im.convert("L")
            bounds = ImageOps.invert(glyph).point(lambda p: 255 if p>32 else 0).getbbox()
            if not bounds:
                raise ValueError(row["original_image"])
            l,t,r,b = bounds
            trim = (max(l-4,0), max(t-4,0), min(r+4,glyph.width), min(b+4,glyph.height))
            samples.append((row,glyph,trim,b-t))
    if len(samples)!=450:
        raise ValueError("Use the complete manifest.")
    return samples,len(all_rows)


def prepare(output,source):
    samples,total = panel(source)
    packet = uuid.uuid4().hex[:12]
    output.mkdir(parents=True,exist_ok=False)
    manifest = []
    pdf = canvas.Canvas(str(output/"simulations.pdf"),pagesize=A4)
    pdf.setTitle("Ranjana | Full-grid density trials")
    for page,(cols,rows) in enumerate(GRIDS,1):
        header(pdf,packet,page,f"Ranjana   /   {cols} x {rows}",
               f"{cols*rows} cells per page     |     {math.ceil(total/(cols*rows))} sheets for both fonts     |     Simulation {page:02}")
        band(pdf,packet,page,cols,rows,rows,0,1,samples,manifest)
        pdf.showPage()
    pdf.save()
    pdf = canvas.Canvas(str(output/"print_one_page.pdf"),pagesize=A4)
    pdf.setTitle("Ranjana | Single-sheet print test")
    header(pdf,packet,7,"Ranjana   /   Print density test",
           "Five layouts    |    Same 18 characters in both fonts, plus extra cells    |    Single-sided")
    offset,first = 0.,1
    for idx,(cols,rows) in enumerate(GRIDS[1:]):
        count = math.ceil(36/cols)
        pdf.setFont("Helvetica-Bold",9)
        y = HEIGHT-GRID[1]-offset-11
        pdf.drawString(GRID[0], y, f"{chr(65+idx)}    /    {cols} x {rows}")
        pdf.setFont("Helvetica",8)
        pdf.drawRightString(GRID[2], y, f"{cols*rows} per A4     |     {math.ceil(total/(cols*rows))} sheets for both fonts")
        offset += 17
        band(pdf,packet,7,cols,rows,count,offset,first,samples,manifest)
        first += count*cols
        offset += (GRID[3]-GRID[1])*count/rows + 3
    assert offset-3 <= GRID[3]-GRID[1]
    pdf.showPage()
    pdf.save()
    write_csv(output/"print_manifest.csv",manifest)
    print("Saved",len(manifest),"cells to",output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEFAULT)
    parser.add_argument("--source",type=Path,default=SOURCE)
    args=parser.parse_args()
    prepare(args.output,args.source)
