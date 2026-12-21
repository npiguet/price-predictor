"""Helpers shared by the ``train-picker`` unit tests: tiny scorer and picker
checkpoints, a converted-cards tree, and running the CLI."""

from __future__ import annotations

import numpy as np
import torch

from sealed.domain.card_embedding_layout import FEATURE_COUNT

WIDTH = 40  # 8 text + 32 deterministic features


def make_scorer_checkpoint(path, width=WIDTH):
    from sealed.domain.deck_scorer import DeckScorer, ScorerConfig
    from sealed.infrastructure.checkpoints import ScorerSnapshot, ScorerStore
    cfg = ScorerConfig(
        d_model=width, n_layers=1, n_heads=2, n_seeds=2, d_ff=32,
        mlp_hidden=16, dropout=0.0,
    )
    model = DeckScorer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ScorerStore().save_checkpoint(
        ScorerSnapshot(
            model,
            opt,
            epoch=0,
            best_scorer_accuracy=0.5,
            config=cfg,
            training_config={},
        ),
        path,
    )


def make_cards(cards_dir, n_nonlands=25, n_lands=5):
    from sealed.domain.card_embedding_layout import IS_LAND
    letter_dir = cards_dir / "c"
    letter_dir.mkdir(parents=True)
    names = []
    rng = np.random.default_rng(0)
    for i in range(n_nonlands + n_lands):
        emb = rng.standard_normal(WIDTH).astype(np.float32)
        emb[-FEATURE_COUNT:] = 0.0
        if i >= n_nonlands:
            emb[-FEATURE_COUNT + IS_LAND] = 1.0
        name = f"card{i:02d}"
        np.savez(letter_dir / f"{name}.npz", embedding=emb)
        card_type = "land" if i >= n_nonlands else "creature"
        (letter_dir / f"{name}.txt").write_text(
            f"name: {name}\ntypes: {card_type}\n", encoding="utf-8",
        )
        names.append(name)
    return names


def make_picker_checkpoint(path, *, training_config=None, seed=7):
    from sealed.domain.deck_picker import DeckPicker, DeckPickerConfig
    from sealed.infrastructure.checkpoints import PickerSnapshot, PickerStore
    torch.manual_seed(seed)
    cfg = DeckPickerConfig(embedding_dim=WIDTH, n_layers=1, n_heads=2, d_ff=32)
    model = DeckPicker(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path.parent.mkdir(parents=True, exist_ok=True)
    PickerStore().save_checkpoint(
        PickerSnapshot(
            model,
            opt,
            epoch=0,
            best_validation_reward=0.0,
            config=cfg,
            training_config=training_config,
        ),
        path,
    )
    return model


def run_cli(argv: list[str]) -> int:
    from sealed.infrastructure.command_line import build_parser
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)
