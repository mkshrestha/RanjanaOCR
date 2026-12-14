"""TrOCR model/processor loading and generation configuration helpers."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from pathlib import Path
import unicodedata

import torch
from transformers import AddedToken, TrOCRProcessor, VisionEncoderDecoderModel


IAST_TOKENS = ("ś", "ḍ", "ḥ", "ḷ", "ḹ", "ṁ", "ṃ", "ṅ", "ṇ", "ṛ", "ṝ", "ṣ", "ṭ")


LOSS_ALIGNMENT = "seq2seq_same_position_v1"


def aligned_token_loss(logits, labels, vocab_size, num_items_in_batch=None, **kwargs):
    """VisionEncoderDecoder already shifts decoder inputs. Never shift labels again."""
    loss = torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, vocab_size), labels.reshape(-1),
        ignore_index=-100, reduction="mean" if num_items_in_batch is None else "sum",
    )
    if num_items_in_batch is not None:
        loss = loss / torch.as_tensor(num_items_in_batch, device=loss.device)
    return loss


def configure_training_loss(model):
    # Transformers 4.57.6 otherwise falls back to ForCausalLMLoss.
    model.loss_function = aligned_token_loss
    model.config.ranjana_loss_alignment = LOSS_ALIGNMENT


def validate_decoder_vocabulary(model: VisionEncoderDecoderModel, tokenizer) -> None:
    decoder = model.decoder
    size = len(tokenizer)
    if (
        decoder.get_input_embeddings().weight.shape[0] != size
        or decoder.get_output_embeddings().weight.shape[0] != size
        or model.config.decoder.vocab_size != size
    ):
        raise ValueError("TrOCR tokenizer size does not match the decoder vocabulary")


def select_iast_tokens(tokenizer, train_rows, min_count: int) -> dict[str, list[int]]:
    """Select safe Latin letter units using only training-label frequencies."""
    counts = Counter()
    for _, label in train_rows:
        units = []
        for char in unicodedata.normalize("NFC", label):
            if units and unicodedata.combining(char):
                units[-1] += char
            else:
                units.append(char)
        counts.update(units)

    candidates = dict.fromkeys(IAST_TOKENS)
    for unit, count in sorted(counts.items()):
        if count >= min_count and not unit.isascii() and unicodedata.name(unit[0], "").startswith("LATIN "):
            candidates[unit] = None

    pieces = {}
    vocab = tokenizer.get_vocab()
    for unit in candidates:
        if unit not in vocab:
            ids = tokenizer.encode(unit, add_special_tokens=False)
            if len(ids) > 1 and tokenizer.decode(ids, clean_up_tokenization_spaces=False) == unit:
                pieces[unit] = ids

    # Test the actual byte-level decoder before changing the training tokenizer.
    probe = deepcopy(tokenizer)
    probe.add_tokens([AddedToken(unit, normalized=False) for unit in pieces])
    safe = {}
    for unit, ids in pieces.items():
        new_ids = probe.encode(unit, add_special_tokens=False)
        if len(new_ids) == 1 and probe.decode(new_ids, clean_up_tokenization_spaces=False) == unit:
            safe[unit] = ids
    skipped = pieces.keys() - safe.keys()
    if skipped:
        print(f"Skipped IAST candidates that failed single-token decoding: {ascii(sorted(skipped))}")
    return safe


@torch.no_grad()
def extend_iast_vocabulary(
    model: VisionEncoderDecoderModel, tokenizer, train_rows=(), min_count: int = 20
) -> list[str]:
    """Append IAST letters and initialize their weights from their old token pieces."""
    validate_decoder_vocabulary(model, tokenizer)
    pieces = select_iast_tokens(tokenizer, train_rows, min_count)
    if not pieces:
        return []
    if tokenizer.add_tokens([AddedToken(unit, normalized=False) for unit in pieces]) != len(pieces):
        raise ValueError("Could not add the requested IAST tokens")

    decoder = model.decoder
    old_scale = getattr(decoder.get_input_embeddings(), "embed_scale", 1.0)
    decoder.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    if getattr(decoder.get_input_embeddings(), "embed_scale", 1.0) != old_scale:
        raise RuntimeError("Resizing the TrOCR embeddings changed their scale")
    # A tied decoder uses the same weights for token inputs and output logits.
    input_weights = decoder.get_input_embeddings().weight
    output_weights = decoder.get_output_embeddings().weight
    weights_to_initialize = [input_weights]
    if output_weights is not input_weights:
        weights_to_initialize.append(output_weights)
    for weights in weights_to_initialize:
        for token, piece_ids in pieces.items():
            weights[tokenizer.convert_tokens_to_ids(token)].copy_(weights[piece_ids].mean(dim=0))

    model.config.vocab_size = len(tokenizer)
    validate_decoder_vocabulary(model, tokenizer)
    return list(pieces)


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
    if getattr(model.config, "ranjana_loss_alignment", None) == LOSS_ALIGNMENT:
        configure_training_loss(model)
    model.to(device)
    return processor, model
