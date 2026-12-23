"""Resume precedence for train-draft-agent: CLI > resumed checkpoint > default."""

from __future__ import annotations

from pathlib import Path

from tests.unit.draft.infrastructure.command_line.trainer_configs import (
    FRESH_PATHS,
    recorded,
    trainer_config,
)


def _config(monkeypatch, argv: list[str], training_config: dict | None = None):
    return trainer_config(monkeypatch, ["train-draft-agent", *argv], training_config)


def test_fresh_run_uses_defaults_and_cli_overrides(monkeypatch) -> None:
    cfg = _config(monkeypatch, ["--lr", "1e-3", *FRESH_PATHS])
    assert cfg.lr == 1e-3                 # explicit CLI
    assert cfg.batch_size == 32           # dataclass default
    assert cfg.validation_fraction == 0.0025     # dataclass default
    assert cfg.evals_per_epoch == 100     # dataclass default
    assert cfg.patience == 30             # dataclass default
    assert cfg.imitation_agents == ("forge-full",)
    assert cfg.drafts_path == Path("d.jsonl")


def test_resume_inherits_then_cli_overrides(monkeypatch) -> None:
    resumed = recorded(
        lr=1e-4,
        batch_size=128,
        validation_fraction=0.01,
        evals_per_epoch=50,
        patience=20,
        imitation_weight=2.0,
        imitation_agents=["forge-full", "forge-r30"],
        drafts_path="old/drafts.jsonl",
        cards_path="old/cards/",
    )
    # Override only the LR (the annealing case) + batch_size on the CLI.
    cfg = _config(
        monkeypatch, ["--resume", "ckpt.pt", "--lr", "3e-5", "--batch-size", "64"], resumed,
    )

    assert cfg.lr == 3e-5                       # CLI override
    assert cfg.batch_size == 64                 # CLI override
    assert cfg.validation_fraction == 0.01             # inherited from checkpoint
    assert cfg.evals_per_epoch == 50            # inherited
    assert cfg.patience == 20                   # inherited
    assert cfg.imitation_weight == 2.0          # inherited
    assert cfg.imitation_agents == ("forge-full", "forge-r30")  # inherited, as tuple
    assert cfg.drafts_path == Path("old/drafts.jsonl")  # inherited path
    assert cfg.cards_path == Path("old/cards/")
    assert cfg.resume == Path("ckpt.pt")


def test_resume_falls_back_to_default_when_neither_cli_nor_checkpoint(monkeypatch) -> None:
    # Checkpoint predates a flag (e.g. no evals_per_epoch stored) -> dataclass default.
    resumed = recorded(lr=1e-4)  # sparse training_config
    cfg = _config(monkeypatch, ["--resume", "ckpt.pt"], resumed)
    assert cfg.lr == 1e-4                # from checkpoint
    assert cfg.evals_per_epoch == 100    # default (absent in checkpoint, no CLI)
    assert cfg.patience == 30            # default
    assert cfg.imitation_agents == ("forge-full",)  # default


def test_lr_decay_flags_default_to_disabled(monkeypatch) -> None:
    cfg = _config(monkeypatch, FRESH_PATHS)
    assert cfg.lr_decay_patience is None   # opt-in: off by default
    assert cfg.lr_decay_factor == 0.1      # dataclass default
    assert cfg.min_lr is None              # => computed as lr * 1e-3 at run time


def test_lr_decay_flags_resolve_from_cli_and_resume(monkeypatch) -> None:
    cfg = _config(monkeypatch, [
        *FRESH_PATHS, "--lr-decay-patience", "10", "--lr-decay-factor", "0.5", "--min-lr", "1e-7",
    ])
    assert cfg.lr_decay_patience == 10
    assert cfg.lr_decay_factor == 0.5
    assert cfg.min_lr == 1e-7
    # Inherited from a resumed checkpoint when not given on the CLI.
    inherited = _config(
        monkeypatch, ["--resume", "ckpt.pt"],
        recorded(lr_decay_patience=8, lr_decay_factor=0.2),
    )
    assert inherited.lr_decay_patience == 8
    assert inherited.lr_decay_factor == 0.2
