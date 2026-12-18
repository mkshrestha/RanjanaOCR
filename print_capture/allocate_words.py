"""Allocate physical sizes independently within each frozen word split."""
from collections import Counter, defaultdict
import random
import unicodedata
from .words import ROOT, inventory, rows
from .word_quality import DEST, GRIDS
from .__main__ import write_csv

FONTS = ("F001","F002")


def allocate():
    assignments,pairs,overlap = inventory()
    vocab = {r["word_id"]:r for r in rows(ROOT/"datasets/vocabulary/words.csv")}
    metrics = {}
    labels = defaultdict(set)
    splits = defaultdict(set)
    for r in rows(DEST/"quality.csv"):
        u,f = r["unit_id"],r["font_id"]
        if (u,f) in metrics:
            raise ValueError(u)
        metrics[u,f] = r
        labels[r["ink_hash"]].add(pairs[u][f]["label"])
        splits[r["ink_hash"]].add(assignments[u])
    if len(metrics)!=100000:
        raise ValueError("Missing measurements")
    result=[]
    for split in ("train","validation"):
        rng=random.Random(42)
        ids=sorted(u for u in assignments if assignments[u]==split)
        target=len(ids)//5
        options=[]
        strata=Counter()
        flags={}
        for u in ids:
            word=vocab[u]
            label=unicodedata.normalize("NFC",word["label"])
            group=(min(4,len(label)//3),min(2,word["source_text"].count(chr(0x94d))))
            strata[group]+=1
            for f in FONTS:
                m=metrics[u,f]
                ink=m["ink_hash"]
                iou,px=float(m["small_iou"]),float(m["small_px"])
                reasons=[]
                if label in overlap: reasons.append("shared_label")
                if len(labels[ink])>1: reasons.append("ambiguous_ink")
                if len(splits[ink])>1: reasons.append("shared_ink")
                if px<25: reasons.append("short_side")
                if iou<.91: reasons.append("detail")
                flags[u,f]=reasons
                # Favor magnification when detail is at risk. Spread remaining slots randomly.
                risk=(1-iou)+max(0,32-px)*.008+max(0,float(m["large_iou"])-iou)*.3
                options.append((u,f,group,risk))
        used=set()
        sizes={}
        # Reserve a large view for the most fragile words, subject to per-font caps.
        taken=Counter()
        for u,f,g,risk in sorted(options,key=lambda t:-t[3]):
            if u not in used and taken[f]<target//2:
                sizes[u,f]="large"
                taken[f]+=1
                used.add(u)
        # Fill small slots proportionally across length and conjunct bins. A word
        # with either view flagged keeps both views at medium or larger.
        safe={u for u in ids if all(not flags[u,f] for f in FONTS)}
        pool=defaultdict(list)
        for u,f,g,risk in options:
            if u in safe and u not in used and f==FONTS[0]:
                pool[g].append(u)
        for candidates in pool.values():
            rng.shuffle(candidates)
        if sum(map(len,pool.values()))<2*target:
            raise ValueError("Insufficient protected capacity for small grid")
        import heapq
        queue=[(1/strata[g],g) for g in pool if pool[g]]
        heapq.heapify(queue)
        selected=Counter()
        for i in range(2*target):
            _,g=heapq.heappop(queue)
            u=pool[g].pop()
            sizes[u,FONTS[i%2]]="small"
            used.add(u)
            selected[g]+=1
            if pool[g]:
                heapq.heappush(queue,((selected[g]+1)/strata[g],g))
        # Remaining large views provide variation even for straightforward words.
        rng.shuffle(options)
        for u,f,g,risk in options:
            if u not in used and taken[f]<target:
                sizes[u,f]="large"
                taken[f]+=1
                used.add(u)
        if taken!=Counter({f:target for f in FONTS}):
            raise ValueError(taken)
        print(split,"safe",len(safe),"flags",Counter(x for z in flags.values() for x in z))
        for u in ids:
            for f in FONTS:
                size=sizes.get((u,f),"medium")
                m=metrics[u,f]
                result.append(dict(unit_id=u,font_id=f,split=split,size=size,
                    protection="|".join(flags[u,f]),ink_hash=m["ink_hash"],
                    projected_px=m[size+"_px"],retention=m[size+"_iou"],
                    shared_label=int("shared_label" in flags[u,f])))
    write_csv(DEST/"allocation.csv",result)


if __name__=="__main__":
    allocate()

