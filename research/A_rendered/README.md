# A - Rendered characters and words

[Research index](../README.md) | [Photographed](../B_photographed/README.md) | [Transfer](../C_transfer/README.md)

Use a separate run directory for each stage and model. Keep existing run names stable for the demo, resume logic and benchmark scripts.

| Run | Model | Evidence |
|---|---|---|
| CRNN characters | [best.pt](../../outputs/crnn/stage1_characters/best.pt) | [Split](../../outputs/crnn/stage1_characters/split.csv), [curves](../../outputs/crnn/stage1_characters/training_curves.png), [evaluation](../../outputs/crnn/stage1_characters/evaluation/) |
| CRNN words | [best.pt](../../outputs/crnn/stage2_words/best.pt) | [Split](../../outputs/crnn/stage2_words/split.csv), [curves](../../outputs/crnn/stage2_words/training_curves.png), [evaluation](../../outputs/crnn/stage2_words/evaluation/) |
| Corrected TrOCR characters | [best export](../../outputs/trocr/stage1_characters_corrected/best/) | [Configuration](../../outputs/trocr/stage1_characters_corrected/run_config.json), [training log](../../outputs/trocr/stage1_characters_corrected/training_log.jsonl), [validation](../../outputs/trocr/stage1_characters_corrected/final_eval_metrics.json) |
| Corrected TrOCR words | Dell run, pending import | Expected at `outputs/trocr/stage2_words_corrected/` |

## Reproduction on a fresh training machine

Use the [dataset setup](../../README.md) first. Character training holds out one example per distinct IAST label, giving 16,831 training and 1,859 validation images. Word training assigns 45,000 word IDs to training and 5,000 to validation. Each ID has ten variants. Check repeated spellings separately before claiming unseen vocabulary.

Run each command only after its inputs exist. Save or transfer the original CRNN split files for matched TrOCR runs. The character export uses the corrected loss alignment and IAST tokenizer. The word stage takes the entire best export, including its processor.

```powershell
python -m models.crnn.train --stage characters --epochs 50 --output-dir outputs/crnn/stage1_characters
$cfg = Get-Content configs/crnn.json -Raw | ConvertFrom-Json
$cfg.early_stopping_patience = 50
[IO.File]::WriteAllText((Join-Path $PWD 'outputs/crnn/stage2_50.json'), ($cfg | ConvertTo-Json -Depth 20))
python -m models.crnn.train --stage words --epochs 50 --config outputs/crnn/stage2_50.json --init-from outputs/crnn/stage1_characters/best.pt --output-dir outputs/crnn/stage2_words
python -m models.trocr.train --stage characters --config configs/trocr_optimized.json --epochs 50 --recovery-steps 500 --output-dir outputs/trocr/stage1_characters_corrected
python -m models.trocr.train --stage words --init-from outputs/trocr/stage1_characters_corrected/best --split-manifest outputs/crnn/stage2_words/split.csv --epochs 50 --batch-size 8 --gradient-accumulation-steps 2 --eval-batch-size 16 --optim adafactor --lr 1e-5 --warmup-ratio 0.02 --extend-iast-vocab --dynamic-padding --max-target-length 64 --no-gradient-checkpointing --eval-num-beams 1 --recovery-steps 1000 --output-dir outputs/trocr/stage2_words_corrected
```

These are launch templates. For exact historical settings consult the saved run configs, including early stopping. See the [CRNN guide](../../models/crnn/README.md) and [TrOCR guide](../../models/trocr/README.md) for evaluation and recovery.
