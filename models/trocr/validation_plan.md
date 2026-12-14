# TrOCR word recognition decision plan

## Execution order after the loss diagnosis

This section supersedes the earlier pilot priorities below. No new full run has been authorized or started. Preserve the original images, labels, split manifests and model files.

### 1. Preserve a usable result first

- [ ] On DELL, verify the training parent using stage2_words_iast/run_config.json. The DELL pilots used stage1_characters_iast/best. The ASUS stage1_characters folder came from ACER and is a different run. Do not substitute it. Back up DELL's actual character export and its processor, run config, manifest, logs, trainer state and word checkpoints independently of Git.
- [ ] Confirm the code revision and run the 2,000-image compatibility command below. Match rows_sha256 with decode_20261214_023257/beam1/metrics.json. Compare CER, WER, exact counts, latency and paired gains/losses against 27.09% CER, 78.70% WER and 426/2,000 exact. If the rows differ, resolve the manifest or ordering first. If the gain disappears, audit the prediction files before expanding.
- [ ] If the gain holds, evaluate all 50,000 validation images in a fresh directory and retain the original greedy results. Use separate names for each checkpoint and decoder. If later legacy epoch checkpoints survive, re-rank them on the same panel before claiming epoch one is best under the compatibility decoder.

### 2. Decide whether to repeat character training

- [ ] Inspect DELL's original character training code, environment, loss warnings, tokenizer IDs and run metadata. Check actual target offsets on that checkpoint. A warning or a low CER alone cannot confirm how the weights were trained.
- [ ] Evaluate all 1,859 matched character rows with ordinary greedy generation. If legacy alignment is suspected, repeat with the compatibility decoder. Commands assume the original DELL run directory and a fresh destination.

```powershell
$py = ".\.venv\Scripts\python.exe"
$char = "outputs/archive/trocr/dell/stage1_characters_iast/best"
& $py -m models.trocr.evaluate --checkpoint $char --split validation --unit-types character --batch-size 8 --num-beams 1 --max-length 65 --output-dir outputs/benchmarks/trocr/char_original_greedy
& $py -m models.trocr.evaluate --checkpoint $char --split validation --unit-types character --batch-size 8 --num-beams 1 --max-length 65 --legacy-lag --output-dir outputs/benchmarks/trocr/char_original_lag
```

| Evidence and time | Action | Valid claim |
|---|---|---|
| Stage 1 verified correctly aligned | Reuse its best export with a fresh Stage 2 optimizer | Corrected word training with verified character initialization |
| Stage 1 affected or uncertain, deadline tight | Preserve recovered evaluations. Optionally pilot corrected Stage 2 from old Stage 1 weights | Legacy initialization with corrected word training, if run |
| Stage 1 affected or uncertain, time for a clean comparison | Restart Stage 1 from microsoft/trocr-base-printed with IAST extension and corrected loss. Start Stage 2 from that new best export | Both stages trained with the corrected objective |

Do not resume a legacy optimizer into the new objective. Never mix a newly trained character score with a word checkpoint derived from another character model without identifying both lineages.

### 3. Verify the fix before committing the GPU

- [ ] Run regression tests on DELL. Verify the first batch loss against same-position cross entropy, including padding. Check that the processor and tokenizer round-trip representative targets. Keep the start and end tokens consistent across training and generation.
- [ ] If running a new stage, use a fresh directory. Start with a short pilot and save its predictions. Confirm finite gradients, actual optimizer steps, standard greedy generation and improving exact recognition on short and long targets. If that fails, fit 128 training examples and inspect processed images before spending an epoch. Benchmarks do not save weights.
- [ ] Freeze the schedule and compute budget before full training. Retain the original primary selection rule of lowest validation CER, report WER and exact match at that same checkpoint, and log all costs. Do not choose a schedule using old double-shift scores. The intermediate evaluation milestones below require extra instrumentation. Current training evaluates at epoch boundaries and separately saves recovery checkpoints every 1,000 word steps.
- [ ] Reserve enough time for full validation and writing. Plan roughly 11 hours per word epoch including validation using earlier throughput, then replace the estimate with measured corrected-run timings. Avoid a 50-epoch commitment. Stop optional experiments first.

### 4. Write and archive in parallel

- [ ] Draft methods and dataset tables now. For each result capture the architecture, parent checkpoint, code revision, tokenizer, loss alignment, decoding rule, split hash, epoch, training images seen, elapsed GPU time and hardware. Verify the same image paths and references across systems.
- [ ] Report character and word validation separately. Keep the old greedy baseline, compatibility recovery and any newly trained model in distinct rows. Include loss curves within each objective, CER/WER curves, exact accuracy by length, common insertions/deletions, and paired prediction examples. Treat the 24-image check as debugging evidence only.
- [ ] State that all model choices used validation data. Record any unequal training budgets, label overlap and the difference between synthetic images and independent scans. Do not claim held-out test performance. Put independent capture evaluation in future work unless already available and untouched.
- [ ] Back up checkpoints and tokenizer files on both machines or separate storage. Keep compact metrics, scripts and reports in version control. Verify a restored model reproduces a fixed sample before deleting anything.

## Background and earlier pilot protocol

## Objective and controls

Choose a reproducible word recognizer within the DELL 6 GB GPU budget. Prefer lower word error rate for complete IAST words. Report exact match, macro and micro CER, latency, training hours and peak memory. Retain lowest validation CER for the existing checkpoint policy and additionally identify the lowest WER epoch. Declare the selection rule before a new comparison and apply it consistently to both architectures.

Keep the original data, character initialization, group assignments, tokenizer files and checkpoint-28125 untouched. Keep all 50,000 validation images in the main comparison. Document the 21 shared normalized labels and 210 affected validation images. A sensitivity analysis can exclude these rows from scoring only. A tuned validation score is not a held-out test result. Use independent captures for a separate real-world evaluation if available.

## Decisions before spending another full epoch

1. Freeze an ordered 2,000-image validation panel and a separate diagnostic training panel with short and long targets. Save paths, labels and hashes. Check image-label pairs, image hashes across splits, and processor outputs for cropping or lost detail. Compare the reference paths and normalized text for CRNN and TrOCR.
2. Use the existing word checkpoint in evaluation mode. Compare free generation with next-token predictions given the correct prefix on the same images. Inspect first errors, start and end tokens, early stops, length and token frequency. Confirm the tokenizer used at runtime. The saved tokenizer includes a leading 0 and the decoder also starts at 0. Check actual emitted token IDs before changing anything. Test forcing the first generated BOS only if the model misses it. Keep generation length 65 and greedy decoding as controls.
3. If errors are high even with the correct prefix, try fitting 128 distinct training word images spanning lengths. Check exact generation on those same images without stochastic augmentation. If memorization fails, investigate image processing, token alignment, masks, gradients and optimizer updates before scaling. If training examples fit but held-out images fail, investigate generalization and representation.
4. Repeat one short run twice from identical weights and ordered batches. Record code revision, software versions, hashes, actual learning rates, gradient norms, FP16 scale and skipped updates. Save each pilot model and per-image predictions. Re-evaluate one frozen model at batch sizes 4 and 16. Investigate divergence before interpreting hyperparameter differences.
5. Once controls pass, run one staged trial with a fixed intended scheduler horizon. Evaluate at steps 1,000, 3,000 and 6,000 without resetting the schedule. Retain resumable checkpoints and compare the same rows with checkpoint-28125. Continue if WER and long-word performance improve consistently without unstable updates. Reassess weak or contradictory trends before committing more GPU time. Confirm promising results across matched seeds and the full validation split.

## Resource defaults

Start with dynamic padding, physical batch 8, accumulation 2, evaluation batch 16 and greedy generation. With checkpointing off, measured peak allocation was 5,692 MiB. Enable checkpointing if headroom is insufficient. For an accuracy comparison keep memory settings fixed across contenders. Distinguish gradient checkpointing from saving recovery checkpoints. Preserve a recovery save every 1,000 optimizer steps.

Do not choose a peak learning rate or warmup solely from 1,000-step pilots. The old run reached approximately 1e-5 at step 28,125. Its schedule differed materially from the pilot schedules. Keep beam search, alternate tokenization and preprocessing changes as separate controlled comparisons.

## December 14 update: token alignment takes priority

A numerical test with the word checkpoint reproduced the extra target shift in
the local Transformers 4.57.6 installation. The saved DELL logs show the same
ForCausalLMLoss fallback. VisionEncoderDecoderModel already supplies a shifted
decoder input. The fallback then advances the target by one additional token.

For target [BOS, y1, y2, y3, EOS], the decoder sees [start, BOS, y1, y2, y3].
The old loss scores [y1, y2, y3, EOS, ignored] at those positions. A matching
greedy decoder must predict y1 from start, y2 from start and BOS, then y3
from start, BOS and the predicted y1. This decoder never reads the reference.

In 24 seeded validation images, normal greedy matched the prior DELL outputs
on all rows. It recognized 4/24 words. Forcing BOS alone recognized 0/24.
The legacy lag decoder recognized 19/24. These are diagnostic results from
a small subset. The lag decoder uses raw argmax without the old generation
trigram restriction. Report its results separately from standard generation.
The old training and validation loss values are not comparable to new runs.

First, verify on the same 2,000 images as the overnight decoding trial on DELL:

```powershell
.\.venv\Scripts\python.exe -m models.trocr.evaluate --checkpoint outputs/archive/trocr/dell/stage2_words_iast/checkpoint-28125 --split validation --unit-types word --batch-size 8 --num-beams 1 --max-length 65 --legacy-lag --sample-size 2000 --sample-seed 42 --output-dir outputs/benchmarks/trocr/legacy_lag_2000
```

Compare rows_sha256 with the overnight beam1 metrics. For the full split,
remove --sample-size 2000 and use a fresh output directory. Preserve the
original reports. Use the same legacy diagnostic on the old character best
checkpoint if it was trained under the same loss. Do not silently treat
a compatibility decoder as a newly trained standard model.

New training uses explicit same-position loss and records its alignment in
the model config and run_config.json. Do not resume a legacy optimizer state.
For a short recovery pilot, initialize from the existing character weights
in a new output directory. For a fully corrected two-stage comparison, train
both stages under the corrected loss and keep the old baseline separately.
