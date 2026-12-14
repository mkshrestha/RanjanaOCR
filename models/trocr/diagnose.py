"""Read-only word checkpoint diagnostic. Run from the project root."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import torch

from models.trocr.legacy_decode import legacy_decode
from evaluation.metrics import calculate_metrics
from models.trocr.dataset import LabelCSVDataset, collate_dynamic_targets, load_split_rows
from models.trocr.model import load_trocr, validate_decoder_vocabulary
from models.trocr.preprocessing import PreprocessConfig


def summarize(rows):
    scores = calculate_metrics([r["reference"] for r in rows], [r["prediction"] for r in rows])
    scores.update(
        same_position_content_accuracy=sum(r["correct"] for r in rows) / sum(r["tokens"] for r in rows),
        legacy_content_accuracy=sum(r["legacy_correct"] for r in rows) / sum(r["tokens"] for r in rows),
        correct_prefix_exact=sum(r["teacher_exact"] for r in rows) / len(rows),
        wrong_first_special=sum(not r["start_ok"] for r in rows),
        early_eos=sum(r["early_eos"] for r in rows),
        missing_eos=sum(not r["has_eos"] for r in rows),
        shorter_text=sum(len(r["prediction"]) < len(r["reference"]) for r in rows),
    )
    return scores


@torch.inference_mode()
def inspect_batch(model, tok, batch, samples, device):
    labels = batch["labels"].to(device)
    features = model.get_encoder()(batch["pixel_values"].to(device), return_dict=True)
    result = model(encoder_outputs=features, labels=labels, use_cache=False)
    logits = result.logits
    ce = torch.nn.functional.cross_entropy
    direct = ce(logits.flatten(0,1), labels.flatten())
    shifted = ce(logits[:,:-1].flatten(0,1), labels[:,1:].flatten())
    print("native/direct/shifted", result.loss.item(), direct.item(), shifted.item(), flush=True)
    forced = logits.argmax(-1).tolist()
    generated = model.generate(encoder_outputs=features, max_length=65, num_beams=1).tolist()
    aligned = legacy_decode(model, features, tok.bos_token_id, tok.eos_token_id).tolist()
    for (path, ref), target, teacher, seq, alt in zip(samples, labels.tolist(), forced, generated, aligned):
        target = [i for i in target if i != -100]
        if target != tok.encode(ref) or tok.decode(target, skip_special_tokens=True,
                clean_up_tokenization_spaces=False) != ref:
            raise ValueError(f"Target truncation or round-trip failure: {path}")
        if target[0] != tok.bos_token_id or target[-1] != tok.eos_token_id:
            raise ValueError("Expected TrOCR BOS and EOS labels")
        teacher = teacher[:len(target)]
        output = seq[1:]
        eos = tok.eos_token_id
        if eos in output:
            output = output[:output.index(eos)+1]
        yield dict(image_path=path, reference=ref,
                   prediction=tok.decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                   aligned=tok.decode(alt, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                   tokens=len(target)-2, correct=sum(a == b for a,b in zip(target[1:-1], teacher[1:-1])),
                   legacy_correct=sum(a == b for a,b in zip(target[1:-1], teacher)),
                   teacher_exact=teacher == target, start_ok=output[:1] == target[:1],
                   early_eos=eos in output and len(output) < len(target), has_eos=eos in output,
                   native_loss=result.loss.item(), direct_loss=direct.item(), shifted_loss=shifted.item(),
                   target_ids=target, teacher_ids=teacher, generated_ids=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    legacy = Path("outputs/archive/trocr/dell/stage2_words_iast/checkpoint-28125")
    if not legacy.is_dir():
        legacy = Path("outputs/trocr/stage2_words_iast/checkpoint-28125")
    parser.add_argument("--checkpoint", type=Path, default=legacy)
    parser.add_argument("--manifest", type=Path, default=Path("outputs/crnn/stage2_words/split.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=64, help="Images per split")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--variants", action="store_true")
    args = parser.parse_args()
    if min(args.samples,args.batch) < 1:
        parser.error("Positive sample and batch sizes required")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    proc, model = load_trocr(args.checkpoint, device)
    model.eval()
    validate_decoder_vocabulary(model, proc.tokenizer)
    args.output.mkdir(parents=True, exist_ok=False)
    summary = dict(device=device, checkpoint=str(args.checkpoint), seed=42,
                   manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                   decoder_start=model.generation_config.decoder_start_token_id)
    for split in ("validation", "train"):
        panel = random.Random(42).sample(load_split_rows(args.manifest, split), args.samples)
        settings = {split: PreprocessConfig()}
        if args.variants and split == "validation":
            settings.update(no_clahe=PreprocessConfig(do_clahe=False), no_margin=PreprocessConfig(pad_margin_frac=0))
        for name, cfg in settings.items():
            ds = LabelCSVDataset(panel, Path.cwd(), proc, cfg, dynamic_padding=True)
            rows = []
            for start in range(0,len(panel),args.batch):
                samples = panel[start:start+args.batch]
                batch = collate_dynamic_targets([ds[start+i] for i in range(len(samples))])
                rows.extend(inspect_batch(model, proc.tokenizer, batch, samples, device))
                print(name, len(rows), '/', len(panel), flush=True)
            with (args.output / (name+'.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            summary[name] = summarize(rows)
            summary[name]["legacy_greedy"] = calculate_metrics([r["reference"] for r in rows], [r["aligned"] for r in rows])
            summary[name]["panel_sha256"] = hashlib.sha256(json.dumps(panel).encode()).hexdigest()
            (args.output/'summary.json').write_text(json.dumps(summary, indent=2),encoding='utf8')
            print(name,summary[name],flush=True)


if __name__ == '__main__':
    main()

