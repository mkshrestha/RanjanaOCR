"""Find likely dotted-circle placeholders in printed artwork without changing labels."""
from collections import Counter
import unicodedata
import cv2
import numpy as np
import pypdfium2 as pdfium
from PIL import Image
from .words import DEST,ROOT,rows,write_csv


def review():
    # Known examples in the frozen font renders. This visual heuristic cannot
    # certify spelling or detect every unsupported combination.
    examples={"F001":("W026013",(32,55,66,89)),"F002":("W012307",(69,43,110,82))}
    templates={}
    for font,(uid,rect) in examples.items():
        path,=(ROOT/"datasets/raw/images/words").glob(f"{uid}_*/{uid}_{font}_ORIGINAL.png")
        with Image.open(path) as im:
            templates[font]=np.asarray(im.convert("L").crop(rect))
    vocab={r["word_id"]:r["source_text"] for r in rows(ROOT/"datasets/vocabulary/words.csv")}
    records=[]
    n=0
    for job in rows(DEST/"index.csv"):
        folder=DEST/job["batch"]
        entries=iter(rows(folder/"print_manifest.csv"))
        with pdfium.PdfDocument(folder/"print.pdf") as doc:
            for i in range(len(doc)):
                page=doc[i]
                for obj in list(page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE]))[5:]:
                    r=next(entries)
                    n+=1
                    bitmap=obj.get_bitmap()
                    ink=np.asarray(bitmap.to_pil().convert("L"))
                    pattern=templates[r["font_id"]]
                    score=0.
                    if all(a>=b for a,b in zip(ink.shape,pattern.shape)):
                        score=float(cv2.matchTemplate(ink,pattern,cv2.TM_CCOEFF_NORMED).max())
                    text=vocab[r["unit_id"]]
                    reasons=[]
                    if score>=.84:
                        reasons.append("possible_dotted_circle")
                    if unicodedata.category(text[0]).startswith("M"):
                        reasons.append("initial_mark")
                    if reasons:
                        records.append(dict(batch=folder.name,page=r["page_id"],cell=r["cell"],
                            unit_id=r["unit_id"],font_id=r["font_id"],source_text=text,label=r["label"],
                            review="|".join(reasons),similarity=round(score,4)))
                page.close()
        if next(entries,None) is not None:
            raise ValueError(folder)
        print(folder.name,n,len(records),flush=True)
    if n!=100000 or not all(any(r["unit_id"]==uid and r["font_id"]==f and r["similarity"]>.84
                                for r in records) for f,(uid,_) in examples.items()):
        raise ValueError("Check reference templates or coverage")
    write_csv(DEST/"source_review.csv",records)
    print(Counter(r["review"] for r in records))


if __name__=="__main__":
    review()
