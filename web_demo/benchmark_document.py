"""Exercise page segmentation and recognition on held-out rendered word pairs."""
import csv
from collections import defaultdict
from io import BytesIO
from pathlib import Path

from PIL import Image
import torch

from document_ocr import segment, read_regions
from web_demo.api import checkpoint_path, load_model


def main():
    source = Path("outputs/crnn/stage2_words/evaluation/predictions.csv")
    pairs = defaultdict(dict)
    with source.open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            path = Path(row["image_path"])
            if path.stem.endswith("_ORIGINAL"):
                pairs[row["reference"]][path.stem.split("_")[-2]] = path
    # The first 30 pairs were used for development.
    examples = [(key, pair) for key, pair in pairs.items() if {"F001","F002"} <= pair.keys()][30:60]
    if len(examples) != 30:
        raise ValueError("Expected at least 60 complete validation pairs.")
    device, model, state = load_model("crnn",checkpoint_path("crnn_word"))
    for font in ("F001", "F002"):
        images = []
        for _, pair in examples:
            with Image.open(pair[font]) as im:
                images.append(im.convert("L"))
        width = max(im.width for im in images)+40
        height = max(im.height for im in images)+8
        page = Image.new("L",(3*width+40,10*height+40),255)
        for i, im in enumerate(images):
            page.paste(im,(20+i%3*width,20+i//3*height))
        buf = BytesIO()
        page.rotate(2,expand=True,fillcolor=255).save(buf,"JPEG",quality=75)
        _, angle, regions = segment(Image.open(buf))
        print(font, "regions", len(regions), "correction", angle)
        if [r.line for r in regions] != [i//3+1 for i in range(30)]:
            raise ValueError("Unexpected page layout.")
        with torch.inference_mode():
            readings = read_regions(regions,model,state,device)
        errors = [(ref,r.prefix+word+r.suffix) for (ref,_),(word,_),r in zip(examples,readings,regions)
                  if r.prefix+word+r.suffix != ref]
        print(f"{30-len(errors)}/30 exact", errors)


if __name__ == "__main__":
    main()
