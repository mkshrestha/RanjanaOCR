"""TrOCR model/processor loading and generation configuration helpers."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


IAST_TOKENS = ("ś", "ḍ", "ḥ", "ḷ", "ḹ", "ṁ", "ṃ", "ṅ", "ṇ", "ṛ", "ṝ", "ṣ", "ṭ")


def validate_decoder_vocabulary(model: VisionEncoderDecoderModel, tokenizer) -> None:
    decoder = model.decoder
    size = len(tokenizer)
    if (
        decoder.get_input_embeddings().weight.shape[0] != size
        or decoder.get_output_embeddings().weight.shape[0] != size
        or model.config.decoder.vocab_size != size
    ):
        raise ValueError("TrOCR tokenizer size does not match the decoder vocabulary")


@torch.no_grad()
def extend_iast_vocabulary(model: VisionEncoderDecoderModel, tokenizer) -> list[str]:
    """Append IAST letters and initialize their weights from their old token pieces."""
    validate_decoder_vocabulary(model, tokenizer)
    vocab = tokenizer.get_vocab()
    tokens = [token for token in IAST_TOKENS if token not in vocab]
    if not tokens:
        return []
    fallback_ids = [tokenizer.encode(token, add_special_tokens=False) for token in tokens]
    if tokenizer.add_tokens(tokens) != len(tokens):
        raise ValueError("Could not add the requested IAST tokens")

    decoder = model.decoder
    decoder.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    # A tied decoder uses the same weights for token inputs and output logits.
    input_weights = decoder.get_input_embeddings().weight
    output_weights = decoder.get_output_embeddings().weight
    weights_to_initialize = [input_weights]
    if output_weights is not input_weights:
        weights_to_initialize.append(output_weights)
    for weights in weights_to_initialize:
        for token, piece_ids in zip(tokens, fallback_ids):
            weights[tokenizer.convert_tokens_to_ids(token)].copy_(weights[piece_ids].mean(dim=0))

    model.config.vocab_size = len(tokenizer)
    validate_decoder_vocabulary(model, tokenizer)
    return tokens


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
