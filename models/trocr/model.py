"""TrOCR model/processor loading and generation configuration helpers."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


def configure_model_for_generation(
    model: VisionEncoderDecoderModel,
    processor: TrOCRProcessor,
    max_target_length: int,
) -> None:
    """Set decoder token IDs and beam-search defaults on the TrOCR model."""
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.eos_token_id = processor.tokenizer.sep_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    model.generation_config.decoder_start_token_id = model.config.decoder_start_token_id
    model.generation_config.pad_token_id = model.config.pad_token_id
    model.generation_config.eos_token_id = model.config.eos_token_id
    model.generation_config.max_length = max_target_length
    model.generation_config.early_stopping = True
    model.generation_config.no_repeat_ngram_size = 3
    model.generation_config.length_penalty = 1.0
    model.generation_config.num_beams = 4


def load_trocr(
    pretrained: str | Path,
    device: str | torch.device,
) -> tuple[TrOCRProcessor, VisionEncoderDecoderModel]:
    """Load a TrOCR processor and VisionEncoderDecoderModel onto `device`."""
    pretrained_str = str(pretrained)
    processor = TrOCRProcessor.from_pretrained(pretrained_str)
    model = VisionEncoderDecoderModel.from_pretrained(pretrained_str)
    model.to(device)
    return processor, model
