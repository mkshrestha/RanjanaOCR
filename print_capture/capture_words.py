"""Register photographed validation sheets and recover the original word canvases."""
import hashlib
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .__main__ import (align, cell_geometry, crop_cell, decode_page_qr,
                       decode_photo_qr, write_csv)
from .registration import offsets, translated, normalize_paper
from .words import ROOT, DEST, rows

BASE = DEST.parent/"validation"
SOURCE = BASE/"photos"
cv2.setNumThreads(2)


def require(ok, context):
    if not ok:
        raise ValueError(context)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def catalog():
    index = {r["packet"]: r for r in rows(DEST/"index.csv") if r["batch"].startswith("validation_")}
    pages = defaultdict(list)
    for packet, entry in index.items():
        for r in rows(DEST/entry["batch"]/"print_manifest.csv"):
            key = (packet,r["page_id"])
            cell = len(pages[key])+1
            require(r["packet"]==packet and r["split"]=="validation" and int(r["cell"])==cell
                    and cell_geometry(r,cell)[1]==(int(r["row"]),int(r["column"])),key)
            pages[key].append(r)
    require(len(pages)==96 and sum(map(len,pages.values()))==10000,"Unexpected validation inventory")
    return index,pages


def register(photo):
    from .__main__ import WIDTH,HEIGHT,SCALE
    h,w=photo.shape[:2]
    for ratio,k,sigma in ((1,0,0),(.65,0,0),(.5,3,2),(.5,5,1),(.45,0,0),(.8,0,0),(.32,0,0)):
        small=photo if ratio==1 else cv2.resize(photo,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
        # Retry marker detection on a smoothed copy only. Always warp original pixels.
        if k:
            small=cv2.GaussianBlur(cv2.morphologyEx(small,cv2.MORPH_OPEN,np.ones((k,k),np.uint8)),(0,0),sigma)
        try:
            aligned,page,matrix=align(small)
        except ValueError as e:
            failure=str(e)
            continue
        if ratio!=1:
            sx,sy=small.shape[1]/w,small.shape[0]/h
            matrix=matrix @ np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1]])
            aligned=cv2.warpPerspective(photo,matrix,(round(WIDTH*SCALE),round(HEIGHT*SCALE)),borderValue=(255,)*3)
        return aligned,page,matrix
    raise ValueError(failure)

def retry_qr(aligned):
    from .__main__ import qr_regions
    import zxingcpp
    g=cv2.cvtColor(next(qr_regions(aligned,4)),cv2.COLOR_BGR2GRAY)
    for k in (1,3,5):
        for s in (3,2,1):
            v=cv2.GaussianBlur(cv2.morphologyEx(g,cv2.MORPH_OPEN,np.ones((k,k),np.uint8)),(0,0),s)
            for variant in (v,cv2.threshold(v,0,255,cv2.THRESH_OTSU)[1]):
                b=zxingcpp.read_barcode(variant)
                if b:
                    return b.text
    return ""

def word_shifts(aligned,group):
    """Restrict ink detection to the known centered window, away from printed rules."""
    from .__main__ import SCALE
    gray=cv2.cvtColor(aligned,cv2.COLOR_BGR2GRAY)
    # Remove thin dotted grid lines from the displacement votes only.
    soft=cv2.GaussianBlur(gray,(7,7),1.3)
    white=cv2.dilate(soft,np.ones((31,31),np.uint8))
    ink=cv2.morphologyEx((soft<white*.54).astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    smooth=offsets(cv2.cvtColor((1-ink)*255,cv2.COLOR_GRAY2BGR),group)
    shifts=smooth.copy()
    for j,r in enumerate(group):
        a,b,c,d=np.array(cell_geometry(r,int(r["cell"]))[0])*SCALE
        center=np.array([(a+c)/2,(b+d)/2])+smooth[j]
        extent=np.array([float(r["canvas_width_pt"]),float(r["canvas_height_pt"])])*SCALE
        radius=np.minimum(extent/2+18,np.array([c-a,d-b])*.478)
        x,y=np.rint(center-radius).astype(int)
        right,bottom=np.rint(center+radius).astype(int)
        patch=gray[y:bottom,x:right]
        mask=(patch<np.percentile(patch,90)*.58).astype(np.uint8)
        _,ids,stats,_=cv2.connectedComponentsWithStats(mask)
        keep=stats[:,cv2.CC_STAT_AREA]>=15
        keep[0]=False
        ys,xs=np.nonzero(keep[ids])
        if len(xs)<30:
            continue
        midpoint=np.array([x+(xs.min()+xs.max()+1)/2,y+(ys.min()+ys.max()+1)/2])
        delta=midpoint-center
        shifts[j]+=np.where(np.abs(delta)<=18,delta,0)
    return shifts

def process(path,index,pages):
    data = path.read_bytes()
    photo = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    require(photo is not None,path)
    aligned,page,matrix = register(photo)
    code = decode_page_qr(aligned) or decode_photo_qr(photo,aligned) or retry_qr(aligned)
    require(code.startswith("RC1:") and code.endswith(":"+page),(page,code))
    packet = code.split(":")[1]
    require(code==f"RC1:{packet}:{page}" and (packet,page) in pages,code)
    group=pages[packet,page]
    batch=index[packet]["batch"]
    shifts=word_shifts(aligned,group)
    inverse=np.linalg.inv(matrix)
    records=[]
    tmp=BASE/"work"/(path.stem+".tmp")
    with zipfile.ZipFile(tmp,"w") as z:
        for r,shift in zip(group,shifts,strict=True):
            cell=int(r["cell"])
            crop,_=crop_cell(r,cell,photo,aligned,translated(inverse,shift))
            gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
            gray=np.asarray(normalize_paper(Image.fromarray(gray),r))
            require(gray.shape==(int(r["source_height"]),int(r["source_width"])),cell)
            name=f"{r['unit_id']}_{r['font_id']}_{r['size']}_{page}_{cell:03}.png"
            ok,buf=cv2.imencode(".png",gray,[cv2.IMWRITE_PNG_COMPRESSION,3])
            require(ok,name)
            z.writestr("images/"+name,buf.tobytes())
            records.append(dict(image_path="images/"+name,sha256=digest(buf),dx=round(shift[0],2),
                                dy=round(shift[1],2),dark=int((gray<120).sum())))
        z.writestr("page.json",json.dumps(dict(photo=path.name,photo_sha256=digest(data),batch=batch,
                    packet=packet,page_id=page,width=photo.shape[1],height=photo.shape[0],records=records)))
    tmp.replace(tmp.with_suffix(".zip"))
    print(path.name,batch,page,len(group),flush=True)


def collect():
    index,pages=catalog()
    (BASE/"work").mkdir(parents=True,exist_ok=True)
    for p in sorted(SOURCE.glob("*.jpg")):
        cache=BASE/"work"/(p.stem+".zip")
        if cache.exists():
            with zipfile.ZipFile(cache) as z:
                meta=json.loads(z.read("page.json"))
            if meta["photo_sha256"]==digest(p.read_bytes()):
                continue
        try:
            process(p,index,pages)
        except Exception as e:
            print("FAILED",p.name,repr(e),flush=True)


if __name__=="__main__":
    collect()






