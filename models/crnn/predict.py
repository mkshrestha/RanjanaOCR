"""Run greedy or beam CTC inference over one image or a directory of images."""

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

from models.crnn.data import _prepare_image, collate_batch  # noqa: E402
from models.crnn.decoding import beam_decode, greedy_decode  # noqa: E402
from models.crnn.runtime import load_checkpoint  # noqa: E402
from utils.paths import get_project_root, resolve_project_path  # noqa: E402

PROJECT_ROOT = get_project_root(Path(__file__))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, action="append", default=[])
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/crnn/predictions/predictions.csv"))
    parser.add_argument("--decode", choices=("greedy", "beam"), default="greedy")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    outputs: list[dict[str, str | float]] = []
    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(paths), args.batch_size):
            batch_paths = paths[offset : offset + args.batch_size]
            items = []
            for path in batch_paths:
                with Image.open(path) as image:
                    tensor = _prepare_image(
                        image,
                        int(config["image_height"]),
                        int(config["max_width"]),
                        bool(config["clahe"]),
                        float(config["clahe_clip_limit"]),
                        tuple(config["clahe_grid_size"]),
                    )
                items.append(
                    {
                        "image": tensor,
                        "width": tensor.shape[-1],
                        "target": torch.empty(0, dtype=torch.long),
                        "label": "",
                        "image_path": str(path),
                        "sample_id": "",
                    }
                )
            batch = collate_batch(items)
            images = batch["images"].to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            logits = model(images)
            lengths = model.output_lengths(batch["widths"])
            if args.decode == "beam":
                predictions = beam_decode(logits, checkpoint["vocabulary"], lengths, args.beam_width)
            else:
                predictions = greedy_decode(logits, checkpoint["vocabulary"], lengths)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - started) / len(batch_paths)
            outputs.extend(
                {"image_path": str(path), "prediction": text, "inference_seconds": elapsed}
                for path, text in zip(batch_paths, predictions)
            )

    output_path = resolve_project_path(args.output_csv, "outputs/crnn/predictions/predictions.csv", PROJECT_ROOT).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_path", "prediction", "inference_seconds"])
        writer.writeheader()
        writer.writerows(outputs)
    print(f"Predictions for {len(outputs)} image(s) saved to {output_path}")


if __name__ == "__main__":
    main()
