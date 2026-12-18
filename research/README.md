# Research and report evidence

| Approach | Evidence on the master copy | Outstanding work |
|---|---|---|
| [A - Rendered](A_rendered/README.md) | Both CRNN stages and corrected TrOCR character training | Import and validate corrected TrOCR words from Dell |
| [B - Photographed](B_photographed/README.md) | Character packet, training and validation captures, Acer package | Collect test photos, train the character models and prepare words |
| [C - Transfer](C_transfer/README.md) | Reuses A's word checkpoints and B's word data | Train separately once both inputs are available |

## Results to cite

Values below are validation scores. CER is the mean per sample. Exact match requires the complete IAST label.

| Model and stage | Samples | CER | Exact match | Evidence |
|---|---:|---:|---:|---|
| CRNN characters | 1,859 | 0.2017% | 99.52% | [Metrics](../outputs/crnn/stage1_characters/evaluation/metrics.json) |
| Corrected TrOCR characters | 1,859 | 0.1345% | 99.78% | [Best model evaluation](../outputs/trocr/stage1_characters_corrected/final_eval_metrics.json) |
| CRNN words | 50,000 | 0.1981% | 98.93% | [Metrics](../outputs/crnn/stage2_words/evaluation/metrics.json) |

[Capture 1 baseline](../outputs/photographed/characters/capture1/evaluation/refined/report.md) measures the rendered character CRNN on phone photographs. It reports **micro** CER. Crop refinement used this collection, so reserve new captures for validation and testing. Report the full set of 3,738 and the subset of 3,712 separately. The [26 flagged originals](../outputs/photographed/characters/capture1/review.csv) form 13 pairs of identical ink with different labels.

Historical experiments are in [the local archive](../archive/). Use them for methods or error analysis when relevant. Keep legacy TrOCR scores separate from the corrected runs.
