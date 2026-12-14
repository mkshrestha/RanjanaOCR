"""Regression checks using local random weights only."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from transformers import TrOCRConfig, TrOCRForCausalLM, ViTConfig, ViTModel, VisionEncoderDecoderModel

from models.trocr.model import configure_training_loss, aligned_token_loss
from models.trocr.legacy_decode import legacy_decode


def test_single_shift_loss():
    encoder = ViTModel(ViTConfig(image_size=16, patch_size=8, hidden_size=16,
                                num_hidden_layers=1, num_attention_heads=2, intermediate_size=32))
    decoder = TrOCRForCausalLM(TrOCRConfig(vocab_size=16, d_model=16, decoder_layers=1,
                              decoder_attention_heads=2, decoder_ffn_dim=32,
                              is_decoder=True, add_cross_attention=True))
    model = VisionEncoderDecoderModel(encoder=encoder, decoder=decoder)
    model.config.decoder_start_token_id = 0
    model.config.pad_token_id = 1
    configure_training_loss(model)
    labels = torch.tensor([[0, 5, 3, 2], [0, 6, 2, -100]])
    assert model.prepare_decoder_input_ids_from_labels(labels).tolist() == [[0,0,5,3],[0,0,6,2]]
    result = model(pixel_values=torch.randn(2,3,16,16), labels=labels)
    expected = torch.nn.functional.cross_entropy(result.logits.flatten(0,1), labels.flatten())
    torch.testing.assert_close(result.loss, expected)
    parts = sum(aligned_token_loss(x, y, 16, 7) for x,y in zip(result.logits, labels))
    torch.testing.assert_close(parts, expected)
    result.loss.backward()
    assert torch.isfinite(model.decoder.get_output_embeddings().weight.grad).all()


def test_legacy_prefix():
    class Dummy:
        config = SimpleNamespace(decoder_start_token_id=0)

        def __call__(self, encoder_outputs, decoder_input_ids, use_cache):
            step = decoder_input_ids.shape[1] - 1
            assert decoder_input_ids[0].tolist() == [0,0,5,7][:step+1]
            logits = torch.zeros(2,1,10)
            logits[0,0,[5,7,8,2][step]] = 1
            logits[1,0,2] = 1
            return SimpleNamespace(logits=logits)
    features = SimpleNamespace(last_hidden_state=torch.zeros(2,1,1))
    assert legacy_decode(Dummy(), features, 0, 2).tolist() == [[5,7,8,2],[2,2,2,2]]
