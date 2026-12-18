"""Allocate original characters to three physical sizes and verify the resulting A4 packet."""
import argparse
import csv
import hashlib
import math
import random
import tempfile
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix

from .layout import ROOT, band, header
from .__main__ import GRID, HEIGHT, box, write_csv

DEST = ROOT / "outputs/photographed/characters/capture1"
GRIDS = {"large": (10,14), "medium": (14,20), "small": (16,22)}
FONTS = ("F001", "F002")
SEED = 42
# Each band has even occupancy, allowing equal numbers from the two fonts.
PLAN = ([[("large",140)]]*5 + [[("medium",272)]]*6 + [[("medium",270)]]*2
        + [[("small",352)]]*2 + [[("large",48),("medium",70),("small",44)]])


def records(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inventory():
    vocab = list(records(ROOT/"datasets/vocabulary/characters.csv"))
    units = {r["word_id"]:r for r in vocab}
    require(len(units)==len(vocab)==1869,"Character inventory changed")
    expected = {(unit,font) for unit in units for font in FONTS}
    sources = {}
    for r in records(ROOT/"datasets/metadata/metadata.csv"):
        if r["unit_type"]!="character" or r["augmentation_type"]!="original":
            continue
        key = unit,font = r["unit_id"],r["font_id"]
        ref = units[unit]
        path = Path(r["original_archive_path"])
        require(key in expected and key not in sources and ref["label"]==r["iast_text"]
                and ref["source_text"]==r["source_text"] and path.name==f"{unit}_{font}_ORIGINAL.png"
                and path.parent.name==unit+"_"+ref["label"],f"Source mismatch {key}")
        sources[key]=dict(unit_id=unit,font_id=font,label=ref["label"],source_text=r["source_text"],
                          original_image=path.as_posix(),image_path=r["image_path"])
    require(set(sources)==expected,"Missing font or unit")
    labels = {r["image_path"]:r["label"] for r in records(ROOT/"datasets/annotations/labels.csv")
              if r["image_path"].endswith("_ORIGINAL.png") and "/characters/" in r["image_path"]}
    for r in sources.values():
        require(labels[r["image_path"]]==r["label"],"Annotation disagreement")
    return [sources[k] for k in sorted(sources)]


def load_sample(row):
    with Image.open(ROOT/row["original_image"]) as im:
        glyph = im.convert("L")
    bounds = ImageOps.invert(glyph).point(lambda p: 255 if p>32 else 0).getbbox()
    require(bounds, "Blank "+row["original_image"])
    l,t,r,b = bounds
    trim = (max(l-4,0),max(t-4,0),min(r+4,glyph.width),min(b+4,glyph.height))
    ink = np.asarray(glyph.crop(bounds))
    row["ink_hash"] = hashlib.sha256(str(ink.shape).encode()+ink.tobytes()).hexdigest()
    # Estimate loss on a 1200-pixel-tall paper image, independent of any OCR predictions.
    x,y,x2,y2 = box(0,0,*GRIDS["small"])
    patch = np.asarray(glyph.crop(trim))
    h,w = patch.shape
    pad = max(1.7,min(x2-x,y2-y)*.065)
    scale = min((x2-x-2*pad)/w,(y2-y-2*pad)/h)*1200/HEIGHT
    tiny = cv2.resize(patch,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(tiny,(0,0),.65)
    restored = cv2.resize(blurred,(w,h),interpolation=cv2.INTER_CUBIC)
    mask = patch<128
    approx = restored<128
    row["retention"] = round(float((mask & approx).sum()/(mask | approx).sum()),5)
    row["short_px"] = round(min(b-t,r-l)*scale,2)
    text = row["source_text"]
    marks = text.count(chr(0x94d))
    row["family"] = ("halant" if text.endswith(chr(0x94d)) else
                     "marked" if 0x901<=ord(text[-1])<=0x903 or 0x93e<=ord(text[-1])<=0x94c else
                     "base" if not marks else "conjunct" if marks==1 else "complex")
    return row,glyph,trim,b-t


def allocate(samples):
    rows = [v[0] for v in samples]
    hashes = defaultdict(set)
    for r in rows:
        hashes[r["ink_hash"]].add(r["label"])
    # Judge like shapes together, with absolute safeguards across families.
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["font_id"],r["family"]].append(r["retention"])
    limits = {k:max(.85,np.percentile(v,20)) for k,v in buckets.items()}
    for r in rows:
        r["review"] = "identical_ink" if len(hashes[r["ink_hash"]])>1 else ""
        r["protected"] = int(bool(r["review"]) or r["short_px"]<20 or
                             r["retention"]<=limits[r["font_id"],r["family"]])
    # Each binary variable chooses a non-medium assignment. At least one
    # view per unit always remains at medium size.
    n = len(rows)
    rng = random.Random(SEED)
    costs, upper = [], []
    for size in ("large","small"):
        for r in rows:
            costs.append(rng.random() + (0.8 if size=="small" else -0.8)*(1-r["retention"]))
            upper.append(0 if size=="small" and r["protected"] else 1)
    ii,jj,low,high = [],[],[],[]
    def constraint(indices,lo,hi):
        jj.extend(indices)
        ii.extend([len(low)]*len(indices))
        low.append(lo)
        high.append(hi)
    for i in range(0,n,2):
        constraint([i,i+1,n+i,n+i+1],0,1)
    for start in (0,n):
        for font in FONTS:
            indices = [i for i,r in enumerate(rows) if r["font_id"]==font]
            constraint([start+i for i in indices],374,374)
            for func in (lambda r:r["family"],lambda r:len(r["label"])):
                groups = defaultdict(list)
                for i in indices:
                    groups[func(rows[i])].append(start+i)
                for group in groups.values():
                    target = len(group)*374/len(indices)
                    constraint(group,math.floor(target),math.ceil(target))
    mat = csr_matrix((np.ones(len(ii)),(ii,jj)),shape=(len(low),2*n))
    result = milp(costs,integrality=1,bounds=Bounds(0,upper),constraints=LinearConstraint(mat,low,high))
    require(result.success,result.message)
    for i,r in enumerate(rows):
        r["size"] = "large" if result.x[i]>.5 else "small" if result.x[n+i]>.5 else "medium"


def distribute(samples):
    rng = random.Random(SEED)
    pages = defaultdict(list)
    used = defaultdict(set)
    for size in ("large","small","medium"):
        slots = [p for p,bands in enumerate(PLAN,151) for s,count in bands if s==size
                 for _ in range(count//2)]
        for font in FONTS:
            indices = [i for i,(r,*_) in enumerate(samples) if r["font_id"]==font and r["size"]==size]
            require(len(indices)==len(slots),"Allocation and page plan differ")
            rng.shuffle(indices)
            # Swap away page collisions, including between sizes on the mixed sheet.
            for j,p in enumerate(slots):
                unit = samples[indices[j]][0]["unit_id"]
                if unit in used[p]:
                    k = next(k for k,q in enumerate(slots) if q!=p and unit not in used[q]
                             and samples[indices[k]][0]["unit_id"] not in used[p])
                    if k<j:
                        used[slots[k]].remove(samples[indices[k]][0]["unit_id"])
                        used[slots[k]].add(unit)
                    indices[j],indices[k] = indices[k],indices[j]
                used[p].add(samples[indices[j]][0]["unit_id"])
            for p,i in zip(slots,indices):
                pages[p,size].append(i)
    for group in pages.values():
        rng.shuffle(group)
    return pages


def render(folder,samples):
    pages = distribute(samples)
    packet = uuid.uuid4().hex[:12]
    pdf = canvas.Canvas(str(folder/"print.pdf"),pagesize=A4)
    pdf.setTitle("Ranjana | Balanced character collection")
    manifest = []
    for p,bands in enumerate(PLAN,151):
        c,r = GRIDS[bands[0][0]]
        title = f"{c} x {r}" if len(bands)==1 else "Mixed sizes"
        total = sum(n for _,n in bands)
        header(pdf,packet,p,f"Ranjana   /   Characters   /   {title}",
               f"Sheet {p-150:02} of 16     |     {total} cells     |     {total//2} per font",large=True)
        offset,first = 0.,1
        for size,num in bands:
            cols,rows = GRIDS[size]
            count = math.ceil(num/cols)
            if len(bands)>1:
                pdf.setFont("Helvetica-Bold",9)
                pdf.drawString(GRID[0],HEIGHT-GRID[1]-offset-12,f"{cols} x {rows}    /    {num} cells")
                offset += 19
            band(pdf,packet,p,cols,rows,count,offset,first,samples,manifest,order=pages[p,size])
            offset += (GRID[3]-GRID[1])*count/rows + 5
            first += num
        require(offset-5<=GRID[3]-GRID[1]+.001,"Bands exceed grid")
        pdf.showPage()
    pdf.save()
    for row in manifest:
        src = samples[row["sample"]-1][0]
        row.update(unit_type="character", **{k:src[k] for k in
            ("source_text","size","family","review","protected","short_px","retention","ink_hash")})
    write_csv(folder/"print_manifest.csv",manifest)
    return manifest


def validate(folder,samples):
    import pypdfium2 as pdfium
    from .__main__ import align, verify_identity, cell_geometry, crop_cell
    from .registration import offsets, translated
    rows = list(records(folder/"print_manifest.csv"))
    by_page = defaultdict(list)
    by_unit = defaultdict(list)
    for r in rows:
        by_page[r["page_id"]].append(r)
        by_unit[r["unit_id"]].append(r)
        src = samples[int(r["sample"])-1][0]
        require(all(r[k]==str(src[k]) for k in ("unit_id","font_id","source_text","label",
            "original_image","size","review","ink_hash")),"Manifest source mismatch")
        require(not (r["size"]=="small" and int(r["protected"])),"Protected small cell")
    require(sorted(int(r["sample"]) for r in rows)==list(range(1,3739)),"Missing or repeated sample")
    for unit,pair in by_unit.items():
        require(sorted(r["font_id"] for r in pair)==list(FONTS) and
                any(r["size"]=="medium" for r in pair) and
                pair[0]["page_id"]!=pair[1]["page_id"],unit)
    require(len(by_unit)==1869 and len(by_page)==16,"Incomplete packet")
    breakdown = []
    for size,per_font in zip(GRIDS,(374,1121,374)):
        for font in FONTS:
            subset = [r for r in rows if r["size"]==size and r["font_id"]==font]
            require(len(subset)==per_font,"Font imbalance")
            breakdown.append(dict(size=size,font=font,total=len(subset),
                **Counter(r["family"] for r in subset),
                **{"length_"+str(i):sum(len(r["label"])==i for r in subset) for i in range(1,6)}))
    write_csv(folder/"balance.csv",breakdown)
    conflicts = sorted((r for r in rows if r["review"]),key=lambda r:r["ink_hash"])
    if conflicts:
        write_csv(folder/"review.csv",conflicts)
    checks = []
    preview = Image.new("RGB",(1000,1400),"#dedede")
    with pdfium.PdfDocument(folder/"print.pdf") as doc:
        require(len(doc)==16,"PDF length")
        for i in range(len(doc)):
            page = doc[i]
            pid = f"P{i+151:03}"
            group = by_page[pid]
            n = len(group)
            require(n==sum(v for _,v in PLAN[i]) and sum(r["font_id"]=="F001" for r in group)*2==n,
                    "Page balance "+pid)
            objects = list(page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE]))
            require(len(objects)==n+5,"Unexpected PDF images")
            raster = page.render(scale=2).to_pil().convert("RGB")
            raster.thumbnail((242,342))
            preview.paste(raster,(4+i%4*250,4+i//4*350))
            camera = page.render(scale=3).to_pil().convert("L")
            gray = cv2.resize(np.asarray(camera),(848,1200),interpolation=cv2.INTER_AREA)
            capture = cv2.imdecode(cv2.imencode(".jpg",gray,[cv2.IMWRITE_JPEG_QUALITY,82])[1],1)
            aligned,detected,matrix = align(capture)
            require(detected==pid,"Page marker mismatch")
            verify_identity(capture,aligned,group[0]["packet"],pid)
            inverse = np.linalg.inv(matrix)
            shifts = offsets(aligned,group)
            scores = []
            for cell,(obj,r,shift) in enumerate(zip(objects[5:],group,shifts),1):
                require(cell==int(r["cell"]) and cell_geometry(r,cell)[1]==(int(r["row"]),int(r["column"])),
                        "Cell geometry mismatch")
                x,y,w,h = (float(r["canvas_"+key+"_pt"]) for key in ("x","y","width","height"))
                require(np.allclose(obj.get_bounds(),(x,HEIGHT-y-h,x+w,HEIGHT-y),atol=.002,rtol=0),
                        f"PDF box mismatch {pid}/{cell}")
                _,glyph,trim,_ = samples[int(r["sample"])-1]
                bitmap = obj.get_bitmap()
                actual = np.asarray(bitmap.to_pil().convert("L"))
                require(np.array_equal(actual,np.asarray(glyph.crop(trim))),f"PDF pixels {pid}/{cell}")
                crop,_ = crop_cell(r,cell,capture,aligned,translated(inverse,shift))
                require(crop.shape[:2]==(glyph.height,glyph.width),"Restored dimensions")
                score = float(cv2.matchTemplate(crop[:,:,0],np.asarray(glyph),cv2.TM_CCOEFF_NORMED)[0,0])
                require(score>.65,f"Check recovered sample {pid}/{cell} correlation {score}")
                scores.append(score)
            checks.append(dict(page=pid,cells=n,per_font=n//2,qr=detected,verified_pixels=n,
                               min_correlation=round(min(scores),4),review=sum(bool(r["review"]) for r in group)))
            print(checks[-1],flush=True)
    preview.save(folder/"preview.png")
    write_csv(folder/"checks.csv",checks)
    (folder/"photos").mkdir()


def prepare(output):
    require(not output.exists(),"Choose a fresh folder to preserve existing packets")
    output.parent.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        samples = list(pool.map(load_sample,inventory()))
    allocate(samples)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)/"packet"
        folder.mkdir()
        render(folder,samples)
        validate(folder,samples)
        (folder/"sha256.txt").write_text("".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(folder.glob("*"))
            if p.is_file()),encoding="utf-8")
        folder.rename(output)
    print("Verified",output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEST)
    prepare(parser.parse_args().output)
