"""Which text a line is encoded from, on each surface.

The surface itself is the vocabulary file's header
(``tests/unit/effects/infrastructure/test_vocabulary_header.py``).
"""

from __future__ import annotations

from effects.domain.ability_tokenizer import Surface
from effects.domain.line_text import encoding_text
from effects.domain.script_text import script_reading


class _Line:
    def __init__(self, script_text: str) -> None:
        self.script_text = script_text


class TestPairingLoss:
    def test_an_altered_card_has_only_the_script_surface(self):
        """So it contributes no pairing term: there is no prose to pair with,
        and both surfaces read its script reading."""
        line = _Line("NumDmg$ 7")
        assert encoding_text(line, None, Surface.SCRIPT) == script_reading("NumDmg$ 7")
        assert encoding_text(line, None, Surface.PROSE) == script_reading("NumDmg$ 7")

    def test_a_real_card_has_both_surfaces_and_can_pair(self):
        line = _Line("NumDmg$ 3")
        prose = "deal 3 damage to any target"
        assert encoding_text(line, prose, Surface.SCRIPT) == "NumDmg$ 3"
        assert encoding_text(line, prose, Surface.PROSE) == prose


class TestTheEncoderLayer:
    """The encoder's layer computes torch's ``TransformerEncoderLayer`` from
    the same parameters, its self-attention as one call on views of the
    packed projection (``ability_encoder.EncoderLayer``)."""

    @staticmethod
    def _pair():
        import copy

        import torch

        from effects.domain.ability_encoder import EncoderLayer

        torch.manual_seed(0)
        settings = dict(d_model=32, nhead=4, dim_feedforward=64, dropout=0.1,
                        batch_first=True, norm_first=True)
        ours = EncoderLayer(**settings)
        torch_layer = torch.nn.TransformerEncoderLayer(**settings)
        torch_layer.load_state_dict(copy.deepcopy(ours.state_dict()))
        return ours, torch_layer

    def test_its_parameters_are_torch_s(self):
        ours, torch_layer = self._pair()
        assert list(ours.state_dict()) == list(torch_layer.state_dict())

    def test_it_computes_torch_s_layer_outputs_and_gradients(self):
        import torch

        ours, torch_layer = self._pair()
        lengths = torch.tensor([7, 3, 5])
        padding = torch.arange(7).unsqueeze(0) >= lengths.unsqueeze(1)
        source = torch.randn(3, 7, 32)
        results = []
        for layer in (ours, torch_layer):
            layer.eval()
            inputs = source.clone().requires_grad_(True)
            encoder = torch.nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
            output = encoder(inputs, src_key_padding_mask=padding)
            real = output.masked_fill(padding.unsqueeze(-1), 0)
            (real.square().sum() + real[:, 0].sum()).backward()
            results.append((real.detach(), inputs.grad, {
                name: parameter.grad for name, parameter in encoder.named_parameters()}))
        (ours_out, ours_input, ours_grads), (out, input_grad, grads) = results
        assert torch.allclose(ours_out, out, atol=1e-5)
        assert torch.allclose(ours_input, input_grad, atol=1e-5)
        assert ours_grads.keys() == grads.keys()
        for name, gradient in grads.items():
            assert torch.allclose(ours_grads[name], gradient, atol=1e-5), name
