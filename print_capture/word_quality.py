"""Measure legibility at sheet scale without using OCR predictions."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from .words import inventory, sample, rows, ROOT
from .__main__ import HEIGHT, box, write_csv

GRIDS = {"large":(5,16), "medium":(6,18), "small":(7,20)}
DEST = ROOT/"outputs/photographed/words/balanced"
cv2.setNumThreads(1)


def measure(row):
    _, image, trim, _ = sample(row)
    patch = np.asarray(image.crop(trim))
    h,w = patch.shape
    mask = patch < 128
    x,y,iw,ih = cv2.boundingRect(mask.astype(np.uint8))
    if not iw:
        raise ValueError(row)
    ink = patch[y:y+ih,x:x+iw]
    rec = dict(unit_id=row["unit_id"],font_id=row["font_id"],
               ink_hash=hashlib.sha256(str(ink.shape).encode()+ink.tobytes()).hexdigest())
    for size,grid in GRIDS.items():
        a,b,c,d = box(0,0,*grid)
        pad=max(1.7,min(c-a,d-b)*.065)
        scale=min((c-a-2*pad)/w,(d-b-2*pad)/h)*1200/HEIGHT
        tiny=cv2.resize(patch,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
        approx=cv2.resize(cv2.GaussianBlur(tiny,(0,0),.65),(w,h),interpolation=cv2.INTER_CUBIC)<128
        rec[size+"_iou"]=round(float((mask & approx).sum()/(mask | approx).sum()),5)
        rec[size+"_px"]=round(min(iw,ih)*scale,2)
    return rec


if __name__=="__main__":
    DEST.mkdir(parents=True,exist_ok=True)
    _,pairs,_=inventory()
    data=[pairs[u][f] for u in sorted(pairs) for f in sorted(pairs[u])]
    results=[]
    with ThreadPoolExecutor(6) as pool:
        for i in range(0,len(data),2500):
            results.extend(pool.map(measure,data[i:i+2500]))
            print(len(results),np.percentile([r["small_iou"] for r in results],[0,10,25,50,75,100]),
                  np.percentile([r["small_px"] for r in results],[0,10,25,50,75,100]),flush=True)
    write_csv(DEST/"quality.csv",results)
