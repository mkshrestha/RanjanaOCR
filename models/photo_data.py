"""Shared Approach B character manifests. Paths are relative to the project root."""
import argparse
import csv
import hashlib
import io
import zipfile
from pathlib import Path

BASE = Path("outputs/photographed/characters")
VARIANTS = {"original", "tone", "focus", "angle", "shadow"}
IDENTITY = ("unit_id", "font_id", "source_text", "label", "review")


def check_capture(rows, split, read_image, expected_count=3738):
    variants = VARIANTS if split == "train" else {"original"}
    cells, ids, paths, pairs = {}, {}, set(), set()
    for row in rows:
        name = row["image_path"]
        if (not name.startswith("images/") or name.count("/") != 1
                or any(c in name for c in "\\:") or not name.endswith(".png")
                or name.casefold() in paths):
            raise ValueError(f"Unsafe or duplicate photo path: {name}")
        paths.add(name.casefold())
        cell = row["page_id"], row["cell"]
        identity = tuple(row[k] for k in IDENTITY)
        key = cell, row["variant"]
        if (row["split"] != split or row["variant"] not in variants or key in pairs
                or row["unit_type"] != "character" or not row["label"].strip()
                or not row["unit_id"].startswith("C") or row["font_id"] not in {"F001","F002"}
                or cells.setdefault(cell, identity) != identity
                or ids.setdefault(identity[:2], cell) != cell):
            raise ValueError(f"Invalid {split} assignment at {cell}")
        pairs.add(key)
        if hashlib.sha256(read_image(name)).hexdigest() != row["sha256"]:
            raise ValueError(f"Photo checksum mismatch: {name}")
    if len(cells) != expected_count or len(pairs) != expected_count * len(variants):
        raise ValueError(f"Incomplete {split} capture")
    return cells


def verify_zip(path):
    with zipfile.ZipFile(path) as z:
        rows = list(csv.DictReader(io.StringIO(z.read("labels.csv").decode("utf-8-sig"))))
        if len(z.namelist()) != len(set(z.namelist())) or set(z.namelist()) != {
                "labels.csv", *(r["image_path"] for r in rows)}:
            raise ValueError("Unexpected package contents")
        check_capture(rows, "train", z.read)
    return rows


def match(train, validation, expected_count=3738):
    # Each pair contains the capture rows and a function reading the corresponding PNG.
    left = check_capture(train[0], "train", train[1], expected_count)
    right = check_capture(validation[0], "validation", validation[1], expected_count)
    if left != right:
        raise ValueError("Capture 2 labels or print positions differ from Capture 1")
    if {r["sha256"] for r in train[0]}.intersection(r["sha256"] for r in validation[0]):
        raise ValueError("Training image reused in validation")


def manifest(root, *, training_only=False):
    base = root / BASE
    inputs = [base / "capture1_train", base / "capture2_validation"]
    if training_only:
        inputs = inputs[:1]
    for folder in reversed(inputs):
        if not (folder / "labels.csv").is_file():
            raise FileNotFoundError(f"Missing {folder}/labels.csv. Prepare both independent captures before training.")
    def load(folder):
        with (folder / "labels.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        return rows, lambda name: (folder / name).read_bytes()
    captures = [load(folder) for folder in inputs]
    if training_only:
        check_capture(captures[0][0], "train", captures[0][1])
    else:
        match(*captures)
    records = []
    for folder, (rows, _) in zip(inputs, captures):
        for r in rows:
            path = (folder / r["image_path"]).relative_to(root).as_posix()
            records.append(dict(r, image_path=path, group_key="unit:" + r["unit_id"]))
    data = io.StringIO(newline="")
    writer = csv.DictWriter(data, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    payload = data.getvalue().encode("utf-8")
    target = base / ("training_only.csv" if training_only else "character_split.csv")
    if target.exists():
        if target.read_bytes() != payload:
            raise ValueError("Existing photo manifest differs from supplied captures")
    else:
        temporary = target.with_suffix(".tmp")
        temporary.write_bytes(payload)
        temporary.replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "prepare"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.action == "verify":
        path = root / BASE / "capture1_train.zip"
        if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().split()[0]:
            raise ValueError("Package checksum mismatch")
        rows = verify_zip(path)
        print(f"Verified {len(rows)} images, {len(set(r['label'] for r in rows))} distinct labels")
    else:
        print(manifest(root))
