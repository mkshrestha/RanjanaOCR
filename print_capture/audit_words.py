"""Verify word crops, package unaugmented validation data and score the frozen rendered CRNN."""
from collections import Counter,defaultdict
import csv
import io
import json
import zipfile
import cv2
import numpy as np
from PIL import Image
from .capture_words import catalog,require,digest,BASE,ROOT,SOURCE,rows,write_csv
from .reader import reader
from document_ocr.evaluate import distance


def score(rec,images,predict):
    for r,pred in zip(rec,predict(images),strict=True):
        r.update(prediction=pred,exact_match=int(r["label"]==pred),
                 edits=distance(r["label"],pred))


def audit(wait=False):
    index,pages=catalog()
    staging=BASE/"work"
    photos={key:staging/f"{index[key[0]]['batch']}_{key[1]}.zip" for key in pages}
    require(photos.keys()==pages.keys(),("missing",pages.keys()-photos.keys()))
    require({p.stem for p in SOURCE.glob("*.jpg")}=={p.stem for p in photos.values()},"photo count")
    import torch
    torch.set_num_threads(4)
    predict=reader("stage2_words")
    expected={}
    for r in rows(ROOT/"outputs/crnn/stage2_words/split.csv"):
        if r["split"]=="validation" and r["image_path"].endswith("_ORIGINAL.png"):
            expected[r["image_path"].replace(chr(92),"/")]=r["label"]
    require(len(expected)==10000,len(expected))
    require(len(set(r["unit_id"] for g in pages.values() for r in g))==5000,"unit count")
    listing,labels,results=[],[],[]
    seen=set()
    with zipfile.ZipFile(BASE/"pending.zip","w") as out:
        for key in sorted(photos,key=lambda k:photos[k].name):
            group=pages[key]
            if wait:
                import time
                deadline=time.monotonic()+600
                while not photos[key].exists() and time.monotonic()<deadline:
                    time.sleep(3)

            with zipfile.ZipFile(photos[key]) as z:
                meta=json.loads(z.read("page.json"))
                require((meta["packet"],meta["page_id"])==key,key)
                require(meta["batch"]==index[key[0]]["batch"] and meta["photo"]==f"{meta['batch']}_{key[1]}.jpg",key)
                require(digest((SOURCE/meta["photo"]).read_bytes())==meta["photo_sha256"],key)
                records=meta.pop("records")
                require(len(group)==len(records)==len(z.namelist())-1,key)
                listing.append(dict(**meta,cells=len(records)))
                images=[]
                check=[]
                for r,c in zip(group,records,strict=True):
                    path=r["original_image"]
                    require(path not in seen and expected[path]==r["label"],path)
                    seen.add(path)
                    name=c["image_path"]
                    require(name==f"images/{r['unit_id']}_{r['font_id']}_{r['size']}_{key[1]}_{int(r['cell']):03}.png",name)
                    buf=z.read(name)
                    require(digest(buf)==c["sha256"] and c["dark"]>=30,name)
                    gray=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_GRAYSCALE)
                    with Image.open(ROOT/path) as ref:
                        source=np.array(ref.convert("L"))
                    require(gray.shape==source.shape,name)
                    x,y,w,h=[int(r[k]) for k in ("source_x","source_y","canvas_width_px","canvas_height_px")]
                    patch=gray[y:y+h,x:x+w]
                    edge=sum(int((v<120).sum()) for v in (patch[0],patch[-1],patch[:,0],patch[:,-1]))
                    corr=round(float(cv2.matchTemplate(gray,source,cv2.TM_CCOEFF_NORMED)[0,0]),5)
                    label=dict(image_path=name,**{k:r[k] for k in ("label","unit_id","font_id","size","split","unit_type","packet","page_id","cell","original_image","protection")},variant="original",sha256=c["sha256"])
                    labels.append(label)
                    check.append(dict(image_path=name,label=r["label"],size=r["size"],font_id=r["font_id"],photo=meta["photo"],
                                      correlation=corr,edge_pixels=edge,dark=c["dark"],quality_flag=int(corr<.65 or edge>=3)))
                    images.append(Image.fromarray(gray))
                    out.writestr(name,buf)
                score(check,images,predict)
                results.extend(check)
                print(meta["batch"],key[1],len(results),min(r["correlation"] for r in check),sum(r["quality_flag"] for r in check),flush=True)
            if len(listing)%10==0:
                write_csv(BASE/"progress.csv",results)
        require(seen==expected.keys() and len({r['image_path'] for r in labels})==10000,"coverage")
        counts=Counter((r["unit_id"],r["font_id"]) for r in labels)
        require(len(counts)==10000 and len({u for u,f in counts})==5000,"pairing")
        stream=io.StringIO(newline="")
        writer=csv.DictWriter(stream,fieldnames=labels[0])
        writer.writeheader()
        writer.writerows(labels)
        out.writestr("labels.csv",stream.getvalue().encode("utf-8-sig"))
    with zipfile.ZipFile(BASE/"pending.zip") as z:
        require(len(z.namelist())==10001 and z.testzip() is None,"invalid zip")
    write_csv(BASE/"photo_index.csv",listing)
    write_csv(BASE/"predictions.csv",results)
    (BASE/"labels.csv").write_bytes(stream.getvalue().encode("utf-8-sig"))
    report=[]
    for size in ["large","medium","small","all"]:
        part=[r for r in results if size=="all" or r["size"]==size]
        report.append(dict(size=size,samples=len(part),correct=sum(r["exact_match"] for r in part),
            cer=sum(r["edits"]/len(r["label"]) for r in part)/len(part),
            micro_cer=sum(r["edits"] for r in part)/sum(len(r["label"]) for r in part),
            flagged=sum(r["quality_flag"] for r in part),min_corr=min(r["correlation"] for r in part)))
    print(report)
    write_csv(BASE/"summary.csv",report)
    (BASE/"pending.zip").replace(BASE/"validation.zip")
    (BASE/"validation.sha256").write_text(digest((BASE/"validation.zip").read_bytes())+"  validation.zip\n")


if __name__=="__main__":
    audit()






