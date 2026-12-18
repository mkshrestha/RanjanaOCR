# Image assignments

Images stay in their source directories. The two-stage runs use CSV manifests instead of train, validation and test folders.

| Data | Manifest |
|---|---|
| Rendered characters | [CRNN character split](../../outputs/crnn/stage1_characters/split.csv) |
| Rendered words | [CRNN word split](../../outputs/crnn/stage2_words/split.csv) |
| Photographed training originals | [Capture 1](../../outputs/photographed/characters/capture1/capture1_train_all.csv) |

TrOCR uses the matching CRNN stage manifest. The optional mixed-data workflow creates shared_splits.csv here. Keep that file separate from the stage-specific runs.
