"""Compare recovered character cells with original labels, using identical CRNN preprocessing."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pypdfium2 as pdfium

from ..__main__ import align, crop_cell, decode_page_qr, decode_photo_qr, write_csv
from .density import DEFAULT, ROOT
from ..reader import reader


def captures(page):
    image = np.array(page.render(scale=300/72).to_pil().convert("RGB"))[:,:,::-1].copy()
    yield "pdf", image
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    scan = cv2.GaussianBlur(gray,(0,0),1.15)
    noise = np.random.default_rng(42).normal(0,3,scan.shape).astype(np.int16)
    scan = np.clip(scan.astype(np.int16)+noise,0,255).astype(np.uint8)
    yield "scan", cv2.imdecode(cv2.imencode(".jpg",scan,[cv2.IMWRITE_JPEG_QUALITY,85])[1],1)
    h,w = gray.shape
    src = np.float32([[0,0],[w,0],[w,h],[0,h]])
    dst = np.float32([[85,30],[1340,65],[1390,1930],[40,1970]])
    photo = cv2.warpPerspective(gray,cv2.getPerspectiveTransform(src,dst),(1430,2000),borderValue=140)
    photo = cv2.GaussianBlur(photo,(0,0),.8)
    photo = (photo*np.linspace(.78,1,1430,dtype=np.float32)).astype(np.uint8)
    yield "photo", cv2.imdecode(cv2.imencode(".jpg",photo,[cv2.IMWRITE_JPEG_QUALITY,72])[1],1)


def benchmark(folder):
    from document_ocr.evaluate import distance
    pages = defaultdict(list)
    panel = {}
    with (folder/"print_manifest.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            pages[row["page_id"]].append(row)
            panel[int(row["sample"])] = row
    predict = reader()
    original = []
    for n in sorted(panel):
        with Image.open(ROOT/panel[n]["original_image"]) as im:
            original.append(im.convert("L"))
    baseline = dict(enumerate(predict(original),1))
    results,summary,checks = [],[],[]
    for name in ("simulations","print_one_page"):
        with pdfium.PdfDocument(folder/(name+".pdf")) as doc:
            for idx in range(len(doc)):
                expected = f"P{idx+1:03}" if name=="simulations" else "P007"
                rows = pages[expected]
                for mode,img in captures(doc[idx]):
                    try:
                        aligned,page,matrix = align(img)
                        qr = decode_page_qr(aligned) or decode_photo_qr(img,aligned)
                        if page!=expected or qr!=f"RC1:{rows[0]['packet']}:{expected}":
                            raise ValueError("QR or page mismatch")
                        inverse = np.linalg.inv(matrix)
                        crops = [crop_cell(r,int(r["cell"]),img,aligned,inverse)[0] for r in rows]
                        if any(np.count_nonzero(c[:,:,0]<120)<30 for c in crops):
                            raise ValueError("Blank crop")
                    except ValueError as error:
                        checks.append(dict(page=expected,mode=mode,status=str(error)))
                        print(expected,mode,error,flush=True)
                        continue
                    checks.append(dict(page=expected,mode=mode,status="ok"))
                    predictions = predict([Image.fromarray(c[:,:,0]) for c in crops])
                    groups = defaultdict(list)
                    for r,word in zip(rows,predictions):
                        grid = r["grid_cols"]+"x"+r["grid_rows"]
                        n = int(r["sample"])
                        result = dict(page=page,grid=grid,mode=mode,sample=n,cell=r["cell"],
                            font=r["font_id"],unit=r["unit_id"],label=r["label"],
                            original=baseline[n],prediction=word,edits=distance(r["label"],word),
                            ink_mm=float(r["ink_mm"]))
                        results.append(result)
                        groups[grid].append(result)
                    for grid,group in groups.items():
                        for size in sorted({36 if name=="print_one_page" else 48, min(140,len(group)),len(group)}):
                            part = [v for v in group if v["sample"]<=size]
                            assert len(part)==size
                            summary.append(dict(page=page,grid=grid,mode=mode,n=size,
                                original_correct=sum(v["original"]==v["label"] for v in part),
                                correct=sum(v["edits"]==0 for v in part),
                                exact=round(sum(v["edits"]==0 for v in part)/size,6),
                                micro_cer=round(sum(v["edits"] for v in part)/sum(len(v["label"]) for v in part),6),
                                median_ink_mm=round(float(np.median([v["ink_mm"] for v in part])),2)))
                    print(page,mode,len(rows),sum(r["label"]==v for r,v in zip(rows,predictions)),flush=True)
                    write_csv(folder/"summary.csv",summary)
    write_csv(folder/"checks.csv",checks)
    if results:
        write_csv(folder/"predictions.csv",results)
    if any(c["status"]!="ok" for c in checks):
        raise ValueError("Inspect checks.csv before printing")


def score_capture(folder, recovered):
    """Score the common 36 samples per band in a real pilot export."""
    from document_ocr.evaluate import distance
    with (folder/"print_manifest.csv").open(encoding="utf-8-sig") as f:
        expected = {r["cell"]: r for r in csv.DictReader(f) if r["page_id"]=="P007"}
    with (recovered/"scan_labels.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if (len(rows)!=202 or len({r["image_path"] for r in rows})!=len(rows)
            or {r["cell"] for r in rows}!=set(expected)):
        raise ValueError("Expected all 202 distinct crops from the one-sheet pilot")
    images = []
    for row in rows:
        if any(row[k]!=v for k,v in expected[row["cell"]].items()):
            raise ValueError("Capture and density manifest disagree")
        with Image.open(recovered/row["image_path"]) as im:
            images.append(im.convert("L"))
    texts = reader()(images)
    results = []
    groups = defaultdict(list)
    for row,text in zip(rows,texts):
        grid = row["grid_cols"]+"x"+row["grid_rows"]
        result = dict(grid=grid, cell=row["cell"], sample=row["sample"], font=row["font_id"],
                      label=row["label"], prediction=text, edits=distance(row["label"],text))
        results.append(result)
        if int(row["sample"])<=36:
            groups[grid].append(result)
    summary = []
    for grid,part in groups.items():
        if sorted(int(v["sample"]) for v in part)!=list(range(1,37)):
            raise ValueError("Unmatched band")
        correct = sum(r["edits"]==0 for r in part)
        summary.append(dict(grid=grid,n=len(part),correct=correct,exact=correct/len(part),
                            micro_cer=sum(r["edits"] for r in part)/sum(len(r["label"]) for r in part)))
        print(grid,correct,"/ 36")
    write_csv(recovered/"density_predictions.csv",results)
    write_csv(recovered/"density_summary.csv",summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=DEFAULT)
    parser.add_argument("--recovered",type=Path,help="Score an exported single-page pilot folder")
    args=parser.parse_args()
    if args.recovered:
        score_capture(args.folder,args.recovered)
    else:
        benchmark(args.folder)
