"""Diagnostic greedy decoding for checkpoints trained with a second label shift."""
import torch


@torch.inference_mode()
def legacy_decode(model, features, bos, eos, max_length=65):
    # Training paired [start, BOS, y1, y2, ...] with [y1, y2, y3, ...].
    # Reconstruct that history using predictions only, never reference tokens.
    hidden = features.last_hidden_state
    start = model.config.decoder_start_token_id
    prefix = torch.full((hidden.shape[0], 1), start, device=hidden.device, dtype=torch.long)
    done = torch.zeros_like(prefix[:, 0], dtype=torch.bool)
    outputs = []
    for step in range(max_length - 1):
        logits = model(encoder_outputs=features, decoder_input_ids=prefix, use_cache=False).logits
        token = logits[:, -1].argmax(-1).masked_fill(done, eos)
        outputs.append(token)
        done |= token.eq(eos)
        if done.all():
            break
        previous = torch.full_like(token, bos) if step == 0 else outputs[-2]
        prefix = torch.cat((prefix, previous[:, None]), dim=1)
    return torch.stack(outputs, dim=1)
