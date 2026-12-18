"""Make paired word sheets from the frozen rendered split. Run with python -m print_capture.words."""
import csv
import random
import unicodedata
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from .layout import ROOT, header, band
from .__main__ import write_csv

DEST = ROOT / "outputs/photographed/words/balanced"



def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def inventory():
    vocab = {r["word_id"]: r for r in rows(ROOT/"datasets/vocabulary/words.csv")}
    assignments, pairs = {}, defaultdict(dict)
    counts, labels = Counter(), defaultdict(set)
    for r in rows(ROOT/"outputs/crnn/stage2_words/split.csv"):
        uid = r["group_key"].removeprefix("unit:")
        split = r["split"]
        if assignments.setdefault(uid, split) != split or vocab[uid]["label"] != r["label"]:
            raise ValueError(uid)
        counts[uid] += 1
        labels[split].add(unicodedata.normalize("NFC", r["label"]))
        path = Path(r["image_path"])
        if path.name.endswith("_ORIGINAL.png"):
            unit, font, _ = path.stem.split("_")
            if uid != unit or font in pairs[uid] or path.is_absolute() or ".." in path.parts:
                raise ValueError(path)
            pairs[uid][font] = dict(unit_id=uid, font_id=font, label=r["label"],
                                    original_image=path.as_posix())
    if (Counter(assignments.values()) != {"train":45000, "validation":5000}
            or set(counts.values()) != {10} or set(vocab) != set(assignments)
            or any(set(pairs[u]) != {"F001","F002"} for u in assignments)):
        raise ValueError("Incomplete split or font pair")
    overlap = labels["train"] & labels["validation"]
    print("Cross-split normalized labels:",len(overlap),flush=True)
    return assignments, pairs, overlap


def sample(row):
    with Image.open(ROOT/row["original_image"]) as src:
        image = src.convert("L")
    bounds = ImageOps.invert(image).point(lambda v: 255 if v>32 else 0).getbbox()
    if not bounds:
        raise ValueError(row)
    l,t,r,b = bounds
    return row,image,(max(l-4,0),max(t-4,0),min(r+4,image.width),min(b+4,image.height)),b-t


def packets():
    from .word_quality import GRIDS
    _,pairs,_=inventory()
    grouped=defaultdict(list)
    for r in rows(DEST/"allocation.csv"):
        u,f=r["unit_id"],r["font_id"]
        grouped[r["split"],r["size"],f].append({**pairs[u][f],**r})
    rng=random.Random(42)
    for split in ("validation","train"):
        for size,(cols,nrows) in GRIDS.items():
            fonts=[grouped[split,size,f] for f in ("F001","F002")]
            for items in fonts:
                rng.shuffle(items)
            if not fonts[0] or len(fonts[0])!=len(fonts[1]):
                raise ValueError((split,size))
            items=[item for pair in zip(*fonts) for item in pair]
            limit=100*cols*nrows
            for part,start in enumerate(range(0,len(items),limit),1):
                yield split,size,cols,nrows,part,items[start:start+limit]


def render(job):
    split,size,cols,nrows,part,items=job
    name=f"{split}_{size}_{part:02}"
    folder=DEST/name
    path=folder/"print_manifest.csv"
    if path.exists():
        saved=list(rows(path))
        if len(saved)!=len(items) or not (folder/"print.pdf").exists() or any(
                any(s[k]!=v for k,v in r.items()) for s,r in zip(saved,items)):
            raise ValueError("Inconsistent saved batch "+name)
        manifest=saved
    else:
        folder.mkdir(exist_ok=True)
        packet=uuid.uuid4().hex[:12]
        pdf=canvas.Canvas(str(folder/"print.pdf"),pagesize=A4)
        pdf.setTitle("Ranjana words | "+name)
        manifest=[]
        capacity=cols*nrows
        for page,i in enumerate(range(0,len(items),capacity),1):
            batch=items[i:i+capacity]
            samples=[sample(r) for r in batch]
            header(pdf,packet,page,f"Words   /   {split.title()}   /   {size.title()} {part:02}",
                   f"Page {page:03}    |    {cols} x {nrows}    |    {len(batch)} entries    |    Both fonts",large=True)
            band(pdf,packet,page,cols,nrows,nrows,0,1,samples,manifest,order=list(range(len(batch))))
            for entry,r in zip(manifest[-len(batch):],batch):
                entry.update(r)
                entry.update(unit_type="word",mixed=0,sample=i+entry["cell"])
            pdf.showPage()
        pdf.save()
        tmp=path.with_suffix(".tmp")
        write_csv(tmp,manifest)
        tmp.replace(path)
    print(name,len(manifest),flush=True)
    return dict(batch=name,packet=manifest[0]["packet"],pages=int(manifest[-1]["page_id"][1:]),
                originals=len(manifest),shared_label_images=sum(int(r["shared_label"]) for r in manifest))


if __name__=="__main__":
    with ProcessPoolExecutor(1) as pool:
        index=list(pool.map(render,packets()))
    write_csv(DEST/"index.csv",index)

