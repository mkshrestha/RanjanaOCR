# B - Photographed characters and words

[Research index](../README.md) | [Rendered](../A_rendered/README.md) | [Transfer](../C_transfer/README.md)

Start CRNN with fresh weights and TrOCR with the standard printed base model. Train on photographed characters first, then initialize photographed words from each model's own best character checkpoint. Both trainers support the character stage. Photographed word training is pending.

## Capture 1 - training

| Resource | Purpose |
|---|---|
| [Training ZIP](../../outputs/photographed/characters/capture1_train.zip) and [SHA-256](../../outputs/photographed/characters/capture1_train.sha256) | One portable package of 18,690 images and labels |
| [Print PDF](../../outputs/photographed/characters/capture1/print.pdf) and [placement manifest](../../outputs/photographed/characters/capture1/print_manifest.csv) | Matching 16-sheet packet, P151 through P166 |
| [Photo index](../../outputs/photographed/characters/capture1/photo_index.csv) and [photos](../../outputs/photographed/characters/capture1/photos/) | Original captures and checksums |
| [Training manifest](../../outputs/photographed/characters/capture1/capture1_train_all.csv) and [refined crops](../../outputs/photographed/characters/capture1/refined/) | All 3,738 source images, including 26 flagged examples |
| [Baseline report](../../outputs/photographed/characters/capture1/evaluation/refined/report.md) and [error review](../../outputs/photographed/characters/capture1/evaluation/diagnostics/capture1_review_queue.csv) | Rendered CRNN applied to photographs before training |
| [Augmentation pilot](../../outputs/photographed/characters/augmentation_study/summary.csv) | Parameter selection on 180 crops |

Each crop has four derivatives. Keep every variant in training. The rendered source split records provenance only. The baseline report's 3,712-row subset excludes ambiguous examples for analysis.

## Acer CRNN transfer

[Full 50-epoch package](../../outputs/transfers/Acer_CRNN_B_50.zip) includes both datasets, scripts and configuration. Extract to a fresh directory and run start.py with the existing CUDA environment. Use start.py --resume only after a completed epoch has saved last.pt. The archived deferred launcher is obsolete.

[Capture 2 index](../../outputs/photographed/characters/capture2/photo_index.csv) covers all 16 sheets. All 3,738 original validation crops are included, with [four visual checks](../../outputs/photographed/characters/capture2/reviewed.csv) and 26 ambiguous labels retained. [Validation ZIP](../../outputs/photographed/characters/capture2_validation.zip)

## Individual package transfer

Copy the ZIP and checksum to Downloads on the target laptop. From the repository root run this once in PowerShell.

```powershell
& {
    $zip = Join-Path $HOME 'Downloads/capture1_train.zip'
    $expected = ((Get-Content -LiteralPath (Join-Path $HOME 'Downloads/capture1_train.sha256') -ErrorAction Stop) -split '\s+')[0]
    if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256 -ErrorAction Stop).Hash -ne $expected) { throw 'Checksum mismatch' }
    $target = 'outputs/photographed/characters/capture1_train'
    if (Test-Path -LiteralPath $target) { throw 'Destination already exists' }
    Expand-Archive -LiteralPath $zip -DestinationPath $target -ErrorAction Stop
}
```

The paths in labels.csv start at the extracted directory. Keep new captures outside this directory.

## Remaining collection

Capture 2 supplies validation. Reserve a third capture for testing. Keep each capture independent and unaugmented. These measure new photographs of the same physical sheets. See [capture guidance](../../print_capture/CHARACTERS.md). For words inherit A's 90/10 assignments by word ID and audit duplicate labels. Share the same photo word manifests with C.

## Character training on a separate laptop

Use `python -m models.photo_data verify` on the master copy to verify the training ZIP and checksum. For training, extract both packages under `outputs/photographed/characters/`. The folders must be named `capture1_train` and `capture2_validation`. Each contains labels.csv and images/. The second package uses a separate capture of the same sheets. Use the same label schema with split=validation, variant=original and SHA-256 for each of the 3,738 unaugmented crops.

After the validation collection is ready, prepare the manifest and run each model separately.

```powershell
python -m models.photo_data prepare
python -m models.crnn.train --dataset photographed --stage characters --epochs 50
python -m models.trocr.train --dataset photographed --stage characters --config configs/trocr_optimized.json --recovery-steps 500
```

Both commands verify the capture assignments and use character_split.csv. They save separate runs under outputs/photographed/crnn/stage1_characters and outputs/photographed/trocr/stage1_characters. Capture 3 stays outside training and model selection. The checksum check detects byte-identical reuse. Keep the original camera files to verify independent acquisition.
