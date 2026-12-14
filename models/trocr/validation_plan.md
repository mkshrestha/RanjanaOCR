# TrOCR word recognition decision plan

This is a proposed protocol. It records the decisions following the December 14 pilots. The tests below are pending.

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
.\.venv\Scripts\python.exe -m models.trocr.evaluate --checkpoint outputs/trocr/stage2_words_iast/checkpoint-28125 --split validation --unit-types word --batch-size 8 --num-beams 1 --max-length 65 --legacy-lag --sample-size 2000 --sample-seed 42 --output-dir outputs/trocr/experiments/legacy_lag_2000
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
