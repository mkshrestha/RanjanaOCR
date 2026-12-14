"""Reproduce the web CRNN crop checks with local word validation images."""
import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from web_demo.api import checkpoint_path, recognize


def jpeg(gray):
    encoded = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 65])[1]
    return cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)


def variants(gray):
    yield "original", gray
    yield "jpeg", jpeg(gray)
    x, y, w, h = cv2.boundingRect((gray < 150).astype("uint8"))
    ink = gray[y:y+h, x:x+w]
    yield "tight", np.pad(ink, 3, constant_values=255)
    resized_h = max(1, round(58*h/w))
    if resized_h <= 56:
        resized = cv2.resize(ink, (58, resized_h), interpolation=cv2.INTER_AREA)
        square = np.full((64, 64), 255, np.uint8)
        top = 28 - resized_h//2
        square[top:top+resized_h, 3:61] = resized
        yield "square", square
        yield "square_jpeg", jpeg(square)
    yield "large_margin", np.pad(gray, 65, constant_values=255)
    height, width = gray.shape
    rot = cv2.getRotationMatrix2D((width/2, height/2), 4, 1)
    yield "rotated", cv2.warpAffine(gray, rot, (width, height), borderValue=255)


def main():
    torch.set_num_threads(2)
    path = checkpoint_path("crnn_word")
    folder = Path("outputs/benchmarks/web_crops")
    folder.mkdir(exist_ok=True, parents=True)
    with Path("outputs/crnn/stage2_words/evaluation/predictions.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if "ORIGINAL" in r["image_path"]]
    # Keep the initial development panel separate from the final check.
    development = {r["image_path"].split("/")[-2] for r in random.Random(164).sample(rows, 40)}
    pool = [r for r in rows if r["image_path"].split("/")[-2] not in development]
    totals = {}
    with (folder/"verification.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "image", "ref", "raw", "adaptive"])
        for row in random.Random(71).sample(pool, 50):
            with Image.open(row["image_path"]) as im:
                gray = np.array(im.convert("L"))
            for case, pixels in variants(gray):
                image = Image.fromarray(pixels)
                before = recognize("crnn", image, path)
                after = recognize("crnn", image, path, fit_word=True)
                ref = row["reference"]
                writer.writerow([case, row["image_path"], ref, before, after])
                counts = totals.setdefault(case, [0, 0, 0])
                counts[0] += 1
                counts[1] += before == ref
                counts[2] += after == ref
            f.flush()
    print("Case: [sample count, raw correct, auto-fit correct]", totals)


if __name__ == "__main__":
    main()
