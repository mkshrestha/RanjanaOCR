"""Convolutional recurrent recognizer with CTC output and length accounting."""

from __future__ import annotations

import torch
from torch import nn


class CRNN(nn.Module):
    """Grayscale line/glyph recognizer; class 0 is reserved as CTC blank."""

    def __init__(
        self,
        num_classes: int,
        channels: tuple[int, ...] = (64, 128, 256, 256),
        hidden_size: int = 256,
        lstm_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must include at least one character and CTC blank")
        if len(channels) < 2 or any(channel < 1 for channel in channels):
            raise ValueError("channels must contain at least two positive widths")
        stages: list[nn.Module] = []
        in_channels = 1
        pool_strides = ((2, 2), (2, 2), (2, 1), (2, 1))
        for index, out_channels in enumerate(channels):
            stride = pool_strides[index] if index < len(pool_strides) else (2, 1)
            stages.extend(
                (
                    nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=stride, stride=stride),
                )
            )
            in_channels = out_channels
        self.cnn = nn.Sequential(*stages)
        self.rnn = nn.LSTM(
            input_size=in_channels,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)
        self.num_classes = num_classes

    def output_lengths(self, widths: torch.Tensor) -> torch.Tensor:
        # Two horizontal max-pools have stride 2; later pools preserve width.
        return torch.div(torch.div(widths, 2, rounding_mode="floor"), 2, rounding_mode="floor")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 1:
            raise ValueError("Expected images with shape (batch, 1, height, width)")
        features = self.cnn(images)  # B, C, H', T
        features = features.mean(dim=2).transpose(1, 2)  # B, T, C; supports modest height changes
        recurrent, _ = self.rnn(features)
        return self.classifier(self.dropout(recurrent))  # B, T, num_classes


def ctc_minimum_steps(target: torch.Tensor) -> int:
    """CTC needs one step per target token plus one for adjacent repeats."""
    if target.numel() < 2:
        return target.numel()
    return target.numel() + int((target[1:] == target[:-1]).sum().item())
