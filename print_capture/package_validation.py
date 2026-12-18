"""Audit refined Capture 2 crops and build the unaugmented validation package."""
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw
from models.photo_data import BASE, match, verify_zip
from .evaluate_collection import prepare
from .__main__ import write_csv

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def build():
    base=ROOT/BASE
    first, second=base/"capture1",base/"capture2"
    expected={(r["page_id"],r["cell"]):r for r in rows(first/"print_manifest.csv")}
    hashes={r["sha256"] for r in rows(first/"photo_index.csv")}
    photos=rows(second/"photo_index.csv")
    if len(photos)!=16 or {r["page"] for r in photos}!={p for p,c in expected}:
        raise ValueError("Incomplete or repeated pages")
    training=verify_zip(base/"capture1_train.zip")
    lookup={(r["page_id"],r["cell"]):r for r in training if r["variant"]=="original"}
    target=base/"capture2_validation.zip"
    if target.exists():
        raise FileExistsError(target)
    temp=target.with_suffix(".partial")
    records,checks=[],[]
    with zipfile.ZipFile(temp,"w") as z:
        for item in sorted(photos,key=lambda r:r["page"]):
            page=item["page"]
            digest=hashlib.sha256((second/"photos"/item["filename"]).read_bytes()).hexdigest()
            if digest in hashes or digest!=item["sha256"]:
                raise ValueError("Repeated or altered photo "+page)
            hashes.add(digest)
            folder=second/"refined"/page
            info=json.loads((folder/"capture_report.json").read_text())
            if (info["page_id"]!=page or info["flagged_cells"] or info["identification"]!="qr"
                    or not all(info[k] for k in ("normalize","register","refine_centered"))):
                raise ValueError(info)
            for table in ("scan_labels.csv","review_labels.csv"):
                if not (folder/table).exists():
                    continue
                for row in rows(folder/table):
                    key=page,row["cell"]
                    if any(row[k]!=v for k,v in expected[key].items()):
                        raise ValueError(key)
                    image=folder/row["image_path"]
                    row["image_path"]=image.relative_to(second).as_posix()
                    prepare(row,second)
                    checks.append(row)
                    data=image.read_bytes()
                    name="images/"+image.name
                    z.writestr(name,data)
                    records.append(dict(lookup[key],image_path=name,split="validation",quality_flag=row["quality_flag"],
                                        sha256=hashlib.sha256(data).hexdigest()))
        stream=io.StringIO(newline="")
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
        z.writestr("labels.csv",stream.getvalue(),compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(temp) as z,zipfile.ZipFile(base/"capture1_train.zip") as train:
        saved=list(csv.DictReader(io.StringIO(z.read("labels.csv").decode())))
        match((training,train.read),(saved,z.read))
    checks.sort(key=lambda r:r["correlation"])
    write_csv(second/"crop_checks.csv",checks)
    sheet=Image.new("L",(960,720),255)
    draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(checks[:24]):
        x,y=i%4*240,i//4*120
        draw.text((x,y),f"{r['page_id']} / {r['cell']}  {r['correlation']:.2f}",fill=0)
        for j,path in enumerate([ROOT/r["original_image"],second/r["image_path"]]):
            with Image.open(path) as im:
                im.thumbnail((116,98))
                sheet.paste(im.convert("L"),(x+120*j,y+18))
    sheet.save(second/"lowest_similarity.png")
    print(len(records),"rows",sum(bool(r["review"]) for r in records),"ambiguous",
          sum(r["quality_flag"] for r in checks),"flags",flush=True)
    temp.rename(target)
    target.with_suffix(".sha256").write_text(hashlib.sha256(target.read_bytes()).hexdigest()+"  "+target.name+"\n")


if __name__=="__main__":
    build()
