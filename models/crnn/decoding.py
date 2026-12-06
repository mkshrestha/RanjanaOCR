"""Greedy and prefix beam-search CTC decoders."""

from __future__ import annotations

import math

import torch


def greedy_decode(
    logits: torch.Tensor,
    vocabulary: list[str],
    lengths: torch.Tensor | None = None,
    blank_id: int = 0,
) -> list[str]:
    if logits.ndim != 3:
        raise ValueError("logits must have shape (batch, time, classes)")
    best = logits.argmax(dim=-1).detach().cpu()
    lens = lengths.detach().cpu().tolist() if lengths is not None else [best.shape[1]] * best.shape[0]
    outputs = []
    for sequence, length in zip(best, lens):
        chars: list[str] = []
        previous = None
        for token in sequence[: int(length)].tolist():
            if token != blank_id and token != previous:
                if token - 1 < 0 or token - 1 >= len(vocabulary):
                    raise ValueError(f"Decoded class index {token} is not in vocabulary")
                chars.append(vocabulary[token - 1])
            previous = token
        outputs.append("".join(chars))
    return outputs


def _logadd(*values: float) -> float:
    finite = [value for value in values if value != -math.inf]
    if not finite:
        return -math.inf
    maximum = max(finite)
    return maximum + math.log(sum(math.exp(value - maximum) for value in finite))


def prefix_beam_search(
    log_probs: torch.Tensor,
    vocabulary: list[str],
    beam_width: int = 10,
    blank_id: int = 0,
) -> str:
    """Decode one (time, classes) log-probability matrix using standard CTC prefix beams."""
    if log_probs.ndim != 2 or beam_width < 1:
        raise ValueError("Expected (time, classes) and beam_width >= 1")
    frames = log_probs.detach().cpu().tolist()
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -math.inf)}
    for frame in frames:
        next_beams: dict[tuple[int, ...], tuple[float, float]] = {}
        top_ids = sorted(range(len(frame)), key=frame.__getitem__, reverse=True)[: max(beam_width * 2, 1)]

        def update(
            prefix: tuple[int, ...],
            blank_score: float | None = None,
            nonblank_score: float | None = None,
        ) -> None:
            old_blank, old_nonblank = next_beams.get(prefix, (-math.inf, -math.inf))
            if blank_score is not None:
                old_blank = _logadd(old_blank, blank_score)
            if nonblank_score is not None:
                old_nonblank = _logadd(old_nonblank, nonblank_score)
            next_beams[prefix] = (old_blank, old_nonblank)

        for prefix, (p_blank, p_nonblank) in beams.items():
            total = _logadd(p_blank, p_nonblank)
            update(prefix, blank_score=total + frame[blank_id])
            for token in top_ids:
                if token == blank_id:
                    continue
                score = frame[token]
                if prefix and token == prefix[-1]:
                    update(prefix, nonblank_score=p_nonblank + score)
                    update(prefix + (token,), nonblank_score=p_blank + score)
                else:
                    update(prefix + (token,), nonblank_score=total + score)
        beams = dict(sorted(next_beams.items(), key=lambda item: _logadd(*item[1]), reverse=True)[:beam_width])
    best = max(beams, key=lambda prefix: _logadd(*beams[prefix]))
    if any(token <= 0 or token - 1 >= len(vocabulary) for token in best):
        raise ValueError("Beam decoder produced an invalid vocabulary index")
    return "".join(vocabulary[token - 1] for token in best)


def beam_decode(
    logits: torch.Tensor,
    vocabulary: list[str],
    lengths: torch.Tensor | None = None,
    beam_width: int = 10,
    blank_id: int = 0,
) -> list[str]:
    log_probs = logits.log_softmax(dim=-1).detach().cpu()
    lens = lengths.detach().cpu().tolist() if lengths is not None else [logits.shape[1]] * logits.shape[0]
    return [
        prefix_beam_search(log_probs[index, : int(length)], vocabulary, beam_width, blank_id)
        for index, length in enumerate(lens)
    ]
