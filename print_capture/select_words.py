"""Select paired word originals for a 50-sheet, 6 by 18 photo study."""
import csv
import random
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "outputs/photographed/words/selection"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def select():
    vocab = {r["word_id"]:r for r in rows(ROOT/"datasets/vocabulary/words.csv")}
    groups, originals = {}, defaultdict(dict)
    labels = defaultdict(set)
    counts = Counter()
    for r in rows(ROOT/"outputs/crnn/stage2_words/split.csv"):
        unit = r["group_key"].removeprefix("unit:")
        split = r["split"]
        if groups.setdefault(unit,split)!=split or vocab[unit]["label"]!=r["label"]:
            raise ValueError(unit)
        counts[unit]+=1
        labels[split].add(unicodedata.normalize("NFC",r["label"]))
        path=Path(r["image_path"])
        if path.name.endswith("_ORIGINAL.png"):
            uid,font,_=path.stem.split("_")
            if uid!=unit or font in originals[unit]:
                raise ValueError(path)
            originals[unit][font]=path
    if Counter(groups.values())!={"train":45000,"validation":5000} or set(counts.values())!={10}:
        raise ValueError("Unexpected rendered split")
    overlap = labels["train"] & labels["validation"]
    pilot = {r["unit_id"] for r in rows(ROOT/"archive/print_capture/combined_pilot/print_manifest.csv")
             if r["unit_id"].startswith("W")}
    excluded = overlap | {vocab[u]["label"] for u in pilot}
    rng=random.Random(42)
    result=[]
    seen=set()
    for split,target in [("train",2430),("validation",270)]:
        bins=defaultdict(list)
        candidates=sorted(u for u in groups if groups[u]==split)
        rng.shuffle(candidates)
        for u in candidates:
            r=vocab[u]
            label=unicodedata.normalize("NFC",r["label"])
            if label in seen or label in excluded:
                continue
            seen.add(label)
            bins[len(label),min(2,r["source_text"].count("\u094d"))].append(u)
        total=sum(map(len,bins.values()))
        quotas={k:target*len(g)//total for k,g in bins.items()}
        for k in sorted(bins,key=lambda k:-(target*len(bins[k])%total))[:target-sum(quotas.values())]:
            quotas[k]+=1
        for k in sorted(bins):
            for u in bins[k][:quotas[k]]:
                if set(originals[u])!={"F001","F002"}:
                    raise ValueError(u)
                for font,path in sorted(originals[u].items()):
                    if not (ROOT/path).is_file():
                        raise FileNotFoundError(path)
                    result.append(dict(unit_id=u,split=split,font_id=font,label=vocab[u]["label"],
                                       source_text=vocab[u]["source_text"],original_image=path.as_posix()))
    if len(result)!=5400 or len({r["label"] for r in result})!=2700:
        raise ValueError("Incomplete selection")
    print("Cross-split labels",len(overlap),"pilot IDs",len(pilot),"originals",Counter(r["split"] for r in result))
    return result


if __name__=="__main__":
    selected=select()
    DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/"candidate_words.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
