"""Audit split, size, page identities, physical geometry and every embedded word."""
import argparse
import hashlib
import time
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pypdfium2 as pdfium

from .words import DEST, inventory, rows, sample
from .word_quality import GRIDS
from .__main__ import align, verify_identity, HEIGHT, WIDTH, write_csv, box, cell_geometry


def check(value, where):
    if not value:
        raise ValueError(where)


def inspect(folder):
    records=list(rows(folder/"print_manifest.csv"))
    packet=records[0]["packet"]
    split,size,part=folder.name.split("_")
    cols,nrows=GRIDS[size]
    capacity=cols*nrows
    with pdfium.PdfDocument(folder/"print.pdf") as doc:
        check(len(doc)==(len(records)+capacity-1)//capacity and len(doc)<=100,folder)
        for i in range(len(doc)):
            page=doc[i]
            pid=f"P{i+1:03}"
            group=records[i*capacity:(i+1)*capacity]
            where=(folder.name,pid)
            check(np.allclose(page.get_size(),(WIDTH,HEIGHT)),where)
            objects=list(page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE]))
            check(len(objects)==5+len(group) and len(group)%2==0,where)
            raster=page.render(scale=2).to_pil().convert("RGB")
            if i==0 and part=="01":
                raster.resize((596,842)).save(DEST/f"{split}_{size}_preview.png")
            capture=np.asarray(raster)[:,:,::-1].copy()
            aligned,detected,_=align(capture)
            check(detected==pid,where)
            verify_identity(capture,aligned,packet,pid)
            for j,(r,obj) in enumerate(zip(group,objects[5:])):
                check(r["page_id"]==pid and r["packet"]==packet and int(r["cell"])==j+1
                      and r["font_id"]==("F001","F002")[j%2] and r["size"]==size
                      and r["split"]==split and (int(r["grid_cols"]),int(r["grid_rows"]))==(cols,nrows)
                      and cell_geometry(r,j+1)[1]==(int(r["row"]),int(r["column"])),(where,j))
                x,y,w,h=[float(r[f"canvas_{key}_pt"]) for key in ("x","y","width","height")]
                a,b,c,d=box(j,0,cols,nrows)
                check(a<x<x+w<c and b<y<y+h<d and
                      max(abs(v-u) for v,u in zip(obj.get_bounds(),(x,HEIGHT-y-h,x+w,HEIGHT-y)))<.002,(where,j))
                _,image,trim,_=sample(r)
                bitmap=obj.get_bitmap()
                actual=bitmap.to_pil().convert("L")
                expected=image.crop(trim)
                check(actual.size==expected.size and actual.tobytes()==expected.tobytes(),(where,j))
            page.close()
        result=dict(batch=folder.name,packet=packet,pages=len(doc),images=len(records),
                    sha256=hashlib.sha256((folder/"print.pdf").read_bytes()).hexdigest())
        print(folder.name,len(doc),"verified",flush=True)
        return result


def audit(wait):
    assignments,pairs,overlap=inventory()
    sizes=defaultdict(list)
    seen=set()
    counts=Counter()
    flags={}
    for r in rows(DEST/"allocation.csv"):
        u,f=r["unit_id"],r["font_id"]
        check(assignments[u]==r["split"] and f in pairs[u],r)
        sizes[u].append(r["size"])
        flags[u,f]=r["protection"]
        pairs[u][f].update(r)
        counts[r["split"],r["size"],f]+=1
    check(len(sizes)==50000 and all(len(v)==2 and "medium" in v for v in sizes.values()),"Medium coverage")
    folders=[]
    for split,n in [("validation",5000),("train",45000)]:
        for size,(cols,nrows) in GRIDS.items():
            quota=n*(3 if size=="medium" else 1)//5
            check(all(counts[split,size,f]==quota for f in ("F001","F002")),(split,size))
            limit=100*cols*nrows
            folders.extend(DEST/f"{split}_{size}_{p+1:02}" for p in range((2*quota+limit-1)//limit))
    jobs=[]
    with ProcessPoolExecutor(2) as pool:
        for folder in folders:
            path=folder/"print_manifest.csv"
            deadline=time.monotonic()+1200
            while wait and not path.exists() and time.monotonic()<deadline:
                time.sleep(3)
            for r in rows(path):
                u,f=r["unit_id"],r["font_id"]
                check((u,f) not in seen and assignments[u]==r["split"] and
                      all(r[k]==v for k,v in pairs[u][f].items()),r)
                if r["size"]=="small":
                    check(not any(flags[u,font] for font in pairs[u]) and float(r["projected_px"])>=25
                          and float(r["retention"])>=.91,r)
                seen.add((u,f))
            jobs.append(pool.submit(inspect,folder))
        results=[j.result() for j in jobs]
    check(len(seen)==100000 and sum(r["pages"] for r in results)==950 and
          len({r["packet"] for r in results})==len(results),len(seen))
    write_csv(DEST/"verified.csv",results)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--wait",action="store_true")
    audit(parser.parse_args().wait)

