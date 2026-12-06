"""Run TrOCR inference over one or more images or a directory of images."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from models.trocr.model import load_trocr  # noqa: E402
from models.trocr.preprocessing import PreprocessConfig, preprocess_image  # noqa: E402
from utils.paths import get_project_root, resolve_project_path  # noqa: E402
from utils.text import normalize_text  # noqa: E402

PROJECT_ROOT = get_project_root(Path(__file__))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", type=Path, action="append", default=[])
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/trocr/predictions/predictions.csv"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--deskew", action="store_true", default=False)
    parser.add_argument("--binarize", action="store_true", default=False)
    parser.add_argument("--no-clahe", dest="clahe", action="store_false", default=True)
    args = parser.parse_args()

    paths = list(args.image)
    if args.input_dir:
        paths.extend(
            sorted(
                p
                for p in args.input_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
            )
        )
    paths = list(dict.fromkeys(path.resolve() for path in paths))
    if not paths:
        parser.error("Provide --image (repeatable) and/or --input-dir")
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Image not found: {missing[0]}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor, model = load_trocr(args.checkpoint, device)
    model.eval()
    max_length = args.max_length or getattr(model.generation_config, "max_length", None) or 24
    preprocess_cfg = PreprocessConfig(do_deskew=args.deskew, do_binarize=args.binarize, do_clahe=args.clahe)

    outputs: list[dict[str, str | float]] = []
    with torch.inference_mode():
        for offset in range(0, len(paths), args.batch_size):
            batch_paths = paths[offset : offset + args.batch_size]
            images = []
            for path in batch_paths:
                with Image.open(path) as img:
                    images.append(preprocess_image(img, preprocess_cfg))
            pixel_values = processor(images=images, return_tensors="pt").pixel_values.to(device)
            if device == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            generated_ids = model.generate(pixel_values, max_length=max_length, num_beams=args.num_beams)
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - started) / len(batch_paths)
            preds = processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            for path, pred in zip(batch_paths, preds):
                outputs.append(
                    {
                        "image_path": str(path),
                        "prediction": normalize_text(pred, "NFC", True),
                        "inference_seconds": elapsed,
                    }
                )

    output_path = resolve_project_path(
        args.output_csv, "outputs/trocr/predictions/predictions.csv", PROJECT_ROOT
    ).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_path", "prediction", "inference_seconds"])
        writer.writeheader()
        writer.writerows(outputs)
    print(f"Predictions for {len(outputs)} image(s) saved to {output_path}")


if __name__ == "__main__":
    main()
