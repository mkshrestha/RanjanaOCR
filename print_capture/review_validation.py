"""Check the finished validation archive and report capture quality by page."""
import csv
import io
import statistics
import zipfile
from collections import Counter, defaultdict

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .capture_words import BASE, catalog, digest, require, rows, write_csv


def review(base=BASE):
    index, pages = catalog()
    photos = list(rows(base/"photo_index.csv"))
    labels = list(rows(base/"labels.csv"))
    predictions = list(rows(base/"predictions.csv"))
    archive = base/"validation.zip"
    require(digest(archive.read_bytes()) == (base/"validation.sha256").read_text().split()[0], "ZIP hash")
    require(len(photos)==len({r["photo_sha256"] for r in photos})==96, "duplicate photo")
    require({p.name for p in (base/"photos").iterdir()}=={r["photo"] for r in photos}, "extra photos")
    require(len(labels)==len({r["image_path"] for r in labels})==len({r["sha256"] for r in labels})==10000,
            "duplicate crop or image name")
    pairs=defaultdict(set)
    grouped=defaultdict(list)
    flags=[]
    with zipfile.ZipFile(archive) as z:
        require(len(z.namelist())==10001 and z.read("labels.csv")== (base/"labels.csv").read_bytes(), "ZIP contents")
        for r,p in zip(labels,predictions,strict=True):
            pair=(r["packet"],r["page_id"])
            cell=int(r["cell"])
            ref=pages[pair][cell-1]
            require(all(ref[k]==r[k] for k in ref.keys() & r.keys()), r)
            name=f"images/{ref['unit_id']}_{ref['font_id']}_{ref['size']}_{pair[1]}_{cell:03}.png"
            photo=f"{index[pair[0]]['batch']}_{pair[1]}.jpg"
            require(name==p["image_path"]==r["image_path"] and photo==p["photo"] and p["label"]==r["label"],name)
            pairs[r["unit_id"]].add(r["font_id"])
            buf=z.read(name)
            require(digest(buf)==r["sha256"],name)
            g=cv2.imdecode(np.frombuffer(buf,np.uint8),0)
            require(g.shape==(int(ref["source_height"]),int(ref["source_width"])),name)
            x=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3)
            y=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3)
            edges=cv2.magnitude(x,y)[(g>65)&(g<190)]
            require(len(edges)>0,name)
            p["edge_strength"]=float(np.median(edges))
            grouped[photo].append(p)
            if int(p["quality_flag"]):
                flags.append(dict(**p,unit_id=r["unit_id"],cell=cell,page_id=pair[1]))
        require(len(pairs)==5000 and all(s=={"F001","F002"} for s in pairs.values()),"font pairing")
        if flags:
            preview=Image.new("L",(900,((len(flags)+2)//3)*106),255)
            draw=ImageDraw.Draw(preview)
            for i,r in enumerate(flags):
                img=Image.open(io.BytesIO(z.read(r["image_path"])))
                img.thumbnail((290,82))
                x,y=i%3*300,i//3*106
                preview.paste(img,(x,y))
                draw.text((x,y+84),f"{r['size']} {r['page_id']} / {r['cell']}  {r['unit_id']}",fill=0)
            preview.save(base/"review.png")
            write_csv(base/"review.csv",flags)
    audit=[]
    for photo in photos:
        part=grouped[photo["photo"]]
        require(len(part)==int(photo["cells"])==len(pages[photo["packet"],photo["page_id"]]),photo)
        require(digest((base/"photos"/photo["photo"]).read_bytes())==photo["photo_sha256"],photo)
        edge=[p["edge_strength"] for p in part]
        corr=[float(p["correlation"]) for p in part]
        audit.append(dict(**photo,correct=sum(int(p["exact_match"]) for p in part),
                          median_correlation=round(statistics.median(corr),5),
                          flags=sum(int(p["quality_flag"]) for p in part),
                          median_edge=round(float(np.median(edge)),2),
                          weakest_10pct=round(float(np.percentile(edge,10)),2),
                          below_0_8=sum(c<.8 for c in corr)))
    write_csv(base/"page_audit.csv",audit)
    print("Verified",len(photos),"pages,",len(labels),"crops,",len(flags),"flagged")


if __name__=="__main__":
    review()
