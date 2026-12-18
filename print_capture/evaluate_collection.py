"""Audit and evaluate recovered photos from the balanced character packet."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .characters import DEST, ROOT, records, require
from .__main__ import write_csv
from .reader import reader
from document_ocr.evaluate import distance


def collect(folder, recovery="refined"):
    manifest = {(r["page_id"],r["cell"]):r for r in records(folder/"print_manifest.csv")}
    photos = list(records(folder/"photo_index.csv"))
    require(len(photos)==len(set(r["page"] for r in photos))==16,"Missing or duplicate photos")
    seen = set()
    rows = []
    for photo in photos:
        page = photo["page"]
        original = folder/"photos"/photo["filename"]
        require(hashlib.sha256(original.read_bytes()).hexdigest()==photo["sha256"], page)
        base = folder/recovery/page
        for table in ("scan_labels.csv","review_labels.csv"):
            if not (base/table).is_file():
                continue
            for row in records(base/table):
                key = page,row["cell"]
                require(key not in seen and all(row[k]==v for k,v in manifest[key].items()),str(key))
                require(bool(row["review"])==(table=="review_labels.csv"),"Review mismatch")
                seen.add(key)
                row["image_path"] = (base/row["image_path"]).relative_to(folder).as_posix()
                rows.append(row)
    require(seen==manifest.keys() and len(seen)==3738,"Incomplete recovery")
    require(len({r["image_path"] for r in rows})==len(rows),"Duplicate paths")
    return rows


def prepare(row,folder):
    with Image.open(folder/row["image_path"]) as im:
        image=im.convert("L")
    with Image.open(ROOT/row["original_image"]) as im:
        source=im.convert("L")
    require(source.size==image.size,row["image_path"])
    actual=np.asarray(image)
    row["correlation"]=round(float(cv2.matchTemplate(actual,np.asarray(source),cv2.TM_CCOEFF_NORMED)[0,0]),5)
    x,y,w,h=[int(row[k]) for k in ("source_x","source_y","canvas_width_px","canvas_height_px")]
    patch=actual[y:y+h,x:x+w]
    row["edge_pixels"]=sum(int(np.count_nonzero(v<120)) for v in
                           (patch[0],patch[-1],patch[:,0],patch[:,-1]))
    row["quality_flag"]=int(row["edge_pixels"]>=3 or row["correlation"]<.65)
    return image


def evaluate(folder, recovery="refined"):
    rows=collect(folder,recovery)
    output = folder/"evaluation"
    output.mkdir(exist_ok=True)
    predict=reader()
    if not (output/"originals.csv").exists():
        originals=[]
        for i in range(0,len(rows),400):
            chunk=rows[i:i+400]
            images=[]
            for row in chunk:
                with Image.open(ROOT/row["original_image"]) as im:
                    images.append(im.convert("L"))
            for row,text in zip(chunk,predict(images),strict=True):
                originals.append(dict(sample=row["sample"],unit_id=row["unit_id"],
                                      font=row["font_id"],label=row["label"],original_prediction=text))
        write_csv(output/"originals.csv",originals)
    splits={Path(r["image_path"]).name:r["split"] for r in
            records(ROOT/"outputs/crnn/stage1_characters/split.csv")}
    with ThreadPoolExecutor(6) as pool:
        for i in range(0,len(rows),400):
            chunk=rows[i:i+400]
            images=list(pool.map(lambda r:prepare(r,folder),chunk))
            for r,text in zip(chunk,predict(images),strict=True):
                r.update(prediction=text,edits=distance(text,r["label"]),
                         source_split=splits[Path(r["original_image"]).name])
            print("Scored",i+len(chunk),flush=True)
    if recovery=="refined":
        output=output/"refined"
        output.mkdir(exist_ok=True)
    write_csv(output/"photo_predictions.csv",rows)


def compare(folder, recovery="refined"):
    output=folder/"evaluation"
    base={r["sample"]:r for r in records(output/"originals.csv")}
    if recovery=="refined":
        output=output/"refined"
    results=list(records(output/"photo_predictions.csv"))
    require(len(results)==len(base)==3738,"Incomplete predictions")
    groups=defaultdict(list)
    for r in results:
        ref=base[r["sample"]]
        require((ref["unit_id"],ref["font"],ref["label"])==(r["unit_id"],r["font_id"],r["label"]),"Mismatch")
        r["original_prediction"]=ref["original_prediction"]
        groups["all","all"].append(r)
        groups["page",r["page_id"]].append(r)
        if r["review"]:
            groups["review","ambiguous"].append(r)
            continue
        groups["eligible","all"].append(r)
        for field in ("size","font_id","source_split","family"):
            groups[field,r[field]].append(r)
    summary=[]
    for (group,name),part in groups.items():
        n=len(part)
        before=[r["original_prediction"]==r["label"] for r in part]
        after=[r["prediction"]==r["label"] for r in part]
        summary.append(dict(group=group,name=name,n=n,original_correct=sum(before),correct=sum(after),
                        exact=round(sum(after)/n,6),micro_cer=round(sum(int(r["edits"]) for r in part)/sum(len(r["label"]) for r in part),6),
                        new_errors=sum(a and not b for a,b in zip(before,after)),
                        recovered=sum(b and not a for a,b in zip(before,after)),
                        quality_flags=sum(int(r["quality_flag"]) for r in part)))
    if recovery == "recovered":
        output = output / "first_pass"
        output.mkdir(exist_ok=True)
    write_csv(output/"summary.csv",summary)
    errors=[r for r in results if r["prediction"]!=r["label"]]
    if errors:
        write_csv(output/"errors.csv",errors)
    for name,selected in (("labels", [r for r in results if not r["review"] and not int(r["quality_flag"])]),
                          ("review", [r for r in results if r["review"] or int(r["quality_flag"])])):
        if selected:
            fields=("image_path","label","unit_id","font_id","source_text","page_id","cell",
                    "size","source_split","review","quality_flag")
            write_csv(output/(name+".csv"),[{k:r[k] for k in fields} for r in selected])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=DEST)
    parser.add_argument("--recovery",choices=("recovered","refined"),default="refined")
    args=parser.parse_args()
    evaluate(args.folder,args.recovery)
    compare(args.folder,args.recovery)
