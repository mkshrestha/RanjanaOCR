"""Lightweight synthetic checks for tensor shapes, CTC, decoding, metrics, and checkpoints."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch
from PIL import Image, ImageDraw

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from evaluation.metrics import calculate_metrics, character_error_counts  # noqa: E402
from models.crnn.data import _prepare_image, collate_batch  # noqa: E402
from models.crnn.decoding import beam_decode, greedy_decode  # noqa: E402
from models.crnn.model import CRNN, ctc_minimum_steps  # noqa: E402
from models.crnn.runtime import load_checkpoint, save_checkpoint  # noqa: E402


def main() -> None:
    vocabulary = ["a", "b"]
    model = CRNN(num_classes=3, channels=(8, 16, 24, 24), hidden_size=16, lstm_layers=1, dropout=0.0)
    images = torch.ones((2, 1, 64, 92), dtype=torch.float32)
    logits = model(images)
    lengths = model.output_lengths(torch.tensor([64, 92]))
    assert logits.shape == (2, 23, 3)
    assert lengths.tolist() == [16, 23]

    target_a = torch.tensor([1, 2], dtype=torch.long)
    target_b = torch.tensor([2], dtype=torch.long)
    assert ctc_minimum_steps(torch.tensor([1, 1, 2])) == 4
    ctc_loss = torch.nn.CTCLoss(blank=0, zero_infinity=True)(
        logits.float().log_softmax(-1).transpose(0, 1),
        torch.cat((target_a, target_b)),
        lengths,
        torch.tensor([2, 1]),
    )
    assert torch.isfinite(ctc_loss)

    fixed = torch.tensor([[[0.0, 5.0, 0.0], [5.0, 0.0, 0.0], [0.0, 5.0, 0.0]]])
    assert greedy_decode(fixed, vocabulary) == ["aa"]
    assert beam_decode(fixed, vocabulary, beam_width=3) == ["aa"]
    metric = calculate_metrics([" a ", "b"], ["a", "a"])
    assert metric["exact_matches"] == 1 and metric["samples"] == 2
    assert character_error_counts(["ab"], ["ac"])[("b", "c")] == 1

    canvas = Image.new("RGB", (80, 40), "white")
    ImageDraw.Draw(canvas).rectangle((20, 10, 55, 30), fill="black")
    transformed = _prepare_image(canvas, 64, 256, False, 2.0, (8, 8))
    assert transformed.shape[0] == 1 and transformed.shape[1] == 64
    batch = collate_batch(
        [
            {
                "image": transformed,
                "width": transformed.shape[-1],
                "target": torch.tensor([1]),
                "label": "a",
                "image_path": "dummy.png",
                "sample_id": "dummy",
            }
        ]
    )
    assert batch["images"].shape[0] == 1 and batch["targets"].tolist() == [1]

    test_config = {
        "channels": [8, 16, 24, 24],
        "lstm_hidden_size": 16,
        "lstm_layers": 1,
        "dropout": 0.0,
    }
    test_model = CRNN(3, (8, 16, 24, 24), 16, 1, 0.0)
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "smoke.pt"
        save_checkpoint(
            path,
            {"model_state": test_model.state_dict(), "vocabulary": vocabulary, "config": test_config},
        )
        restored, _ = load_checkpoint(path, torch.device("cpu"))
        assert restored(images).shape == logits.shape
    print("CRNN smoke checks passed (synthetic checks only; no dataset training performed).")


if __name__ == "__main__":
    main()
