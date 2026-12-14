"""Run isolated TrOCR word pilots from the repository root."""
import argparse
import csv
import json
import os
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
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["speed", "quality", "warmup", "decode"])
    parser.add_argument("--lr", choices=["1e-5", "5e-5"], help="Winning LR for warmup trials")
    parser.add_argument("--effective", type=int, choices=[16, 32], help="Winning batch for warmup trials")
    legacy = Path("outputs/archive/trocr/dell/stage2_words_iast/checkpoint-28125")
    if not legacy.is_dir():
        legacy = Path("outputs/trocr/stage2_words_iast/checkpoint-28125")
    parser.add_argument("--checkpoint", type=Path, default=legacy)
    parser.add_argument("--samples", type=int, default=2000, help="Decode subset size")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.mode == "warmup" and not (args.lr and args.effective):
        parser.error("warmup requires --lr and --effective from the quality results")
    if args.mode != "warmup" and (args.lr or args.effective):
        parser.error("--lr and --effective apply only to warmup")
    source = Path("outputs/archive/trocr/dell/stage1_characters_iast/best")
    if not source.is_dir():
        source = Path("outputs/trocr/stage1_characters_iast/best")
    if args.mode == "decode":
        source = args.checkpoint
    dest = Path("outputs/benchmarks/trocr") / datetime.now().strftime(f"{args.mode}_%Y%m%d_%H%M%S")
    if not args.dry_run:
        import torch
        if not torch.cuda.is_available() or not source.is_dir():
            sys.exit(f"Requires CUDA and {source}")
        dest.mkdir(parents=True)
    fields = ["trial", "status", "train_samples_per_second", "peak_allocated_mib",
              "eval_samples_per_second", "eval_peak_mib", "eval_cer", "eval_wer",
              "eval_exact_match", "train_loss", "eval_loss"]
    if args.mode == "decode":
        fields = ["trial", "status", "samples", "cer", "wer", "exact_match_accuracy",
                  "mean_inference_seconds_per_sample", "rows_sha256"]
    rows_hash = None
    for name, cmd in commands(args, source, dest):
        out = dest / name
        print(subprocess.list2cmdline(cmd), flush=True)
        if args.dry_run:
            continue
        log = dest / f"{name}.log"
        with log.open("w", encoding="utf-8") as stream:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                                    encoding="utf-8", errors="replace")
            for line in proc.stdout:
                stream.write(line)
                print(line, end="", flush=True)
            code = proc.wait()
        row = {"trial": name, "status": "ok"}
        if code:
            tail = log.read_text(encoding="utf-8")[-6000:].lower()
            row["status"] = "OOM" if "out of memory" in tail or "outofmemoryerror" in tail else "failed"
        elif args.mode == "decode":
            row.update(json.loads((out / "metrics.json").read_text(encoding="utf-8")))
            if rows_hash is not None and rows_hash != row["rows_sha256"]:
                sys.exit("Decoding runs used different rows. Do not compare.")
            rows_hash = row["rows_sha256"]
        else:
            row.update(json.loads((out / "benchmark_metrics.json").read_text()))
        summary = dest / "summary.csv"
        with summary.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fields, extrasaction="ignore")
            if not stream.tell():
                writer.writeheader()
            writer.writerow(row)
        print(summary, row["status"], flush=True)
        if row["status"] == "failed" or (code and args.mode != "speed"):
            sys.exit(f"Check {log}")


def commands(args, source, dest):
    if args.mode == "decode":
        # Prefer the saved stage manifest and its built-in hash check on DELL.
        extra = [] if (source.parent / "run_config.json").is_file() else [
            "--split-manifest", "outputs/crnn/stage2_words/split.csv"]
        for beams in (1, 4):
            name = f"beam{beams}"
            yield name, [sys.executable, "-u", "-m", "models.trocr.evaluate",
                         "--checkpoint", str(source), "--split", "validation", *extra,
                         "--unit-types", "word", "--batch-size", "4", "--max-length", "65",
                         "--num-beams", str(beams), "--sample-size", str(args.samples),
                         "--sample-seed", "42", "--output-dir", str(dest / name)]
        return
    images = 1600 if args.mode == "speed" else 16000
    settings = trials(args.mode)
    if args.mode == "warmup":
        settings = [(f"warmup_{ratio}", 4, args.effective, True, args.lr, 4, 2000)
                    for ratio in ("0.10", "0.05", "0.01")]
    for name, batch, effective, gc, lr, eval_batch, count in settings:
        extra = ["--warmup-ratio", name.split("_")[-1]] if args.mode == "warmup" else []
        yield name, [sys.executable, "-u", "-m", "models.trocr.train", "--stage", "words",
                     "--init-from", str(source), "--extend-iast-vocab", "--dynamic-padding",
                     "--gradient-checkpointing" if gc else "--no-gradient-checkpointing",
                     "--optim", "adafactor", "--lr", lr, "--batch-size", str(batch),
                     "--gradient-accumulation-steps", str(effective // batch),
                     "--eval-batch-size", str(eval_batch), "--seed", "42", *extra,
                     "--benchmark-steps", str(images // effective),
                     "--benchmark-eval-samples", str(count), "--output-dir", str(dest / name)]


if __name__ == "__main__":
    main()
