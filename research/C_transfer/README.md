# C - Rendered words to photographed words

[Research index](../README.md) | [Rendered](../A_rendered/README.md) | [Photographed](../B_photographed/README.md)

This approach is planned. Reuse each architecture's best rendered word model from A. Fine-tune it directly on B's photographic word training split. Skip the photographic character stage. Keep the parent weights immutable and use a fresh run directory for each model.

| Architecture | Required parent |
|---|---|
| CRNN | [Rendered word checkpoint](../../outputs/crnn/stage2_words/best.pt) |
| TrOCR | Corrected word export with processor and tokenizer from Dell, pending import |

Before training, verify that the photographed word groups inherit the [rendered assignments](../../outputs/crnn/stage2_words/split.csv). Record any cross-split label collisions. Evaluate A, B and C with identical word images, normalization, decoding policy per architecture and metrics. Keep independent test images outside model selection. Measure rendered performance after transfer to check for forgetting.

The existing rendered word commands expect character parents. Dedicated photo training support is still required.
