"""Validate labels, split integrity, image readability, and CTC alignment without training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from models.crnn.data import (  # noqa: E402
    OCRDataset,
    build_vocabulary,
    create_group_splits,
    inspect_dataset,
    load_samples,
    load_split_manifest,
)
from models.crnn.model import ctc_minimum_steps  # noqa: E402
from models.crnn.runtime import load_config  # noqa: E402
from utils.paths import get_project_root, resolve_project_path  # noqa: E402

PROJECT_ROOT = get_project_root(Path(__file__))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "crnn.json")
    parser.add_argument("--labels-csv", type=Path, default=None)
    parser.add_argument("--metadata-csv", type=Path, default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--create-splits", action="store_true", help="Create a deterministic grouped split manifest if absent")
    parser.add_argument("--report", type=Path, default=Path("outputs/crnn/logs/dataset_validation.json"))
    args = parser.parse_args()

    root = args.project_root.resolve()
    config_path = resolve_project_path(args.config, "configs/crnn.json", root)
    config = load_config(config_path)
    labels_csv = resolve_project_path(args.labels_csv, config.get("labels_csv", "datasets/annotations/labels.csv"), root)
    metadata_csv = resolve_project_path(args.metadata_csv, config.get("metadata_csv", "datasets/metadata/metadata.csv"), root)
    manifest = resolve_project_path(args.split_manifest, config.get("split_manifest", "datasets/splits/shared_splits.csv"), root)

    samples = load_samples(labels_csv, metadata_csv, config["unicode_normalization"], config["strip_edge_whitespace"])
    if manifest.is_file():
        assignments = load_split_manifest(
            manifest, samples, config["unicode_normalization"], config["strip_edge_whitespace"]
        )
    elif args.create_splits:
        assignments = create_group_splits(
            samples,
            manifest,
            int(config["seed"]),
            (float(config["train_ratio"]), float(config["validation_ratio"]), float(config["test_ratio"])),
        )
    else:
        raise FileNotFoundError(f"No split manifest at {manifest}; pass --create-splits to prepare one")

    split_samples = {
        split: [s for s in samples if assignments[s.image_path] == split]
        for split in ("train", "validation", "test")
    }
    vocabulary = build_vocabulary([s.label for s in split_samples["train"]])
    vocab_set = set(vocabulary)
    report = {
        "labels_csv": str(labels_csv),
        "metadata_csv": str(metadata_csv),
        "split_manifest": str(manifest),
        "split_sizes": {k: len(v) for k, v in split_samples.items()},
        "vocabulary_size_from_train": len(vocabulary),
        "splits": {},
    }
    for split, rows in split_samples.items():
        split_report = inspect_dataset(rows, root, vocab_set if split != "train" else None)
        if not rows:
            split_report["issues"].append({"kind": "empty_split", "path": "", "detail": "split contains no samples"})
        else:
            dataset = OCRDataset(
                rows,
                root,
                vocabulary,
                int(config["image_height"]),
                int(config["max_width"]),
                bool(config["clahe"]),
                float(config["clahe_clip_limit"]),
                tuple(config["clahe_grid_size"]),
            )
            for index in range(len(dataset)):
                try:
                    item = dataset[index]
                    steps = item["width"] // 4
                    needed = ctc_minimum_steps(item["target"])
                    if steps < needed:
                        split_report["issues"].append(
                            {
                                "kind": "ctc_alignment",
                                "path": item["image_path"],
                                "detail": f"{steps} steps available; {needed} required",
                            }
                        )
                except Exception as exc:
                    split_report["issues"].append(
                        {"kind": "preprocessing", "path": rows[index].image_path, "detail": str(exc)}
                    )
        split_report["valid"] = not split_report["issues"]
        report["splits"][split] = split_report

    output = json.dumps(report, ensure_ascii=False, indent=2)
    print(output)
    if args.report:
        report_path = resolve_project_path(args.report, "outputs/crnn/logs/dataset_validation.json", root)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(output + "\n", encoding="utf-8")
    if any(not details["valid"] for details in report["splits"].values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
