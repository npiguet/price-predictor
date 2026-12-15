"""The ability encoder's input vectors start at one small scale."""

from __future__ import annotations

import torch

from effects.domain.ability_encoder import (
    INPUT_INIT_STD,
    AbilityEncoder,
    AbilityEncoderConfig,
)


class TestInputInitialisation:
    def test_every_input_vector_starts_small(self):
        """Token, position, role and number vectors all start at one small
        scale, so a line's amounts are not drowned by random token codes and
        what training learns dominates the table from the start."""
        torch.manual_seed(0)
        model = AbilityEncoder(AbilityEncoderConfig(
            vocab_size=4000, e_dim=8, d_model=256, n_layers=1, max_seq_len=512,
        ))
        tables = {
            "token": model.token_embedding.weight,
            "position": model.position_embedding.weight,
            "role": model.role_embedding.weight,
            "number base": model.number_embedding.base,
            "number direction": model.number_embedding.direction,
        }
        for name, weight in tables.items():
            assert abs(weight.std().item() - INPUT_INIT_STD) < 0.25 * INPUT_INIT_STD, name
