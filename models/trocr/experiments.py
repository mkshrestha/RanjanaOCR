"""Run isolated TrOCR word pilots from the repository root."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import subprocess
import sys


def trials(mode):
    # name, physical batch, effective batch, checkpointing, LR, eval batch, eval rows
    if mode == "speed":
        for size in (4, 8, 16):
            yield f"baseline_eval{size}", 4, 16, True, "5e-5", size, 512
        for batch, gc in [(8, True), (4, False), (8, False)]:
            yield f"batch{batch}_gc{int(gc)}", batch, 16, gc, "5e-5", 4, 0
    else:
        for effective in (16, 32):
            for lr in ("5e-5", "1e-5"):
                yield f"effective{effective}_lr{lr}", 4, effective, True, lr, 4, 2000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["speed", "quality"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = Path("outputs/trocr")
    source = root / "stage1_characters_iast/best"
    dest = root / "experiments" / datetime.now().strftime(f"{args.mode}_%Y%m%d_%H%M%S")
    if not args.dry_run:
        import torch
        if not torch.cuda.is_available() or not source.is_dir():
            sys.exit(f"Requires CUDA and {source}")
        dest.mkdir(parents=True)
    fields = ["trial", "status", "train_samples_per_second", "peak_allocated_mib",
              "eval_samples_per_second", "eval_peak_mib", "eval_cer", "eval_wer",
              "eval_exact_match", "train_loss", "eval_loss"]
    images = 1600 if args.mode == "speed" else 16000
    for name, batch, effective, gc, lr, eval_batch, count in trials(args.mode):
        out = dest / name
        cmd = [sys.executable, "-u", "-m", "models.trocr.train", "--stage", "words",
               "--init-from", str(source), "--extend-iast-vocab", "--dynamic-padding",
               "--gradient-checkpointing" if gc else "--no-gradient-checkpointing",
               "--optim", "adafactor", "--lr", lr, "--batch-size", str(batch),
               "--gradient-accumulation-steps", str(effective // batch),
               "--eval-batch-size", str(eval_batch), "--seed", "42",
               "--benchmark-steps", str(images // effective),
               "--benchmark-eval-samples", str(count), "--output-dir", str(out)]
        print(subprocess.list2cmdline(cmd), flush=True)
        if args.dry_run:
            continue
        log = dest / f"{name}.log"
        with log.open("w", encoding="utf-8") as stream:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, errors="replace")
            for line in proc.stdout:
                stream.write(line)
                print(line, end="", flush=True)
            code = proc.wait()
        row = {"trial": name, "status": "ok"}
        if code:
            tail = log.read_text(encoding="utf-8")[-6000:].lower()
            row["status"] = "OOM" if "out of memory" in tail or "outofmemoryerror" in tail else "failed"
        else:
            row.update(json.loads((out / "benchmark_metrics.json").read_text()))
        summary = dest / "summary.csv"
        with summary.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fields, extrasaction="ignore")
            if not stream.tell():
                writer.writeheader()
            writer.writerow(row)
        print(summary, row["status"], flush=True)
        if row["status"] == "failed" or (code and args.mode == "quality"):
            sys.exit(f"Check {log}")


if __name__ == "__main__":
    main()
