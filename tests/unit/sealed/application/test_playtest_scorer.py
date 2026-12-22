"""The scorer playtest from its config to its results, the Java workers faked."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from price_predictor.domain.price_model import TransformerConfig
from price_predictor.infrastructure.transformer_model import CardPriceTransformerModel
from sealed.application.playtest_scorer import ScorerPlaytestConfig, run_scorer_playtest
from tests.unit.fake_process import FakeProcess
from tests.unit.sealed.application.deck_building.card_trees import card_tree, pool_of
from tests.unit.sealed.checkpoint_files import save_scorer_checkpoint, tiny_scorer

#: The middle pool has only 10 cards with an embedding, short of the 23 a deck takes.
_POOLS = [pool_of("p"), pool_of("q"), pool_of("r")]
_EMBEDDED = [*_POOLS[0], *_POOLS[1][:10], *_POOLS[2]]


class _FakeForge:
    """The Java workers: pools from ``_POOLS``, a forge-best deck of its pool's
    first card, and a scorer deck that wins only against its own pool's."""

    def __init__(self) -> None:
        self.pool_args: list[str] = []

    def run(self, main_class, *, main_args=(), input_text="", run=None):
        if main_class.endswith("PoolMain"):
            self.pool_args = main_args
            pools_path = Path(main_args[main_args.index("--pools-path") + 1])
            (pools_path / "pools.txt").write_text(
                "".join(f"MKM;{'|'.join(pool)}\n" for pool in _POOLS), encoding="utf-8")
        decks = "".join(line.split("|")[0] + "\n" for line in input_text.splitlines())
        return SimpleNamespace(returncode=0, stdout=decks, stderr="")

    @staticmethod
    def start(command, **_kwargs):
        (matches,) = [
            arg.partition("=")[2] for arg in command if arg.startswith("-Dmatches.file=")]
        rows = [row.split(";") for row in Path(matches).read_text(encoding="utf-8").splitlines()]
        Path(f"{matches}-outcomes.txt").write_text(
            "".join("2;0\n" if a[0] == b[0] else "0;2\n" for a, b in rows), encoding="utf-8")
        return FakeProcess()


@pytest.fixture
def forge(monkeypatch) -> _FakeForge:
    fake = _FakeForge()
    infrastructure = "price_predictor.infrastructure"
    monkeypatch.setattr(f"{infrastructure}.jvm_processes.run_forge_worker", fake.run)
    monkeypatch.setattr(
        f"{infrastructure}.forge_classpath.build_forge_classpath", lambda: "classpath")
    monkeypatch.setattr("subprocess.Popen", fake.start)
    return fake


@pytest.fixture
def config(tmp_path) -> ScorerPlaytestConfig:
    save_scorer_checkpoint(tmp_path / "scorer.pt", tiny_scorer())
    return ScorerPlaytestConfig(
        checkpoint=tmp_path / "scorer.pt", cards=card_tree(tmp_path / "cards", _EMBEDDED),
        pools=3, workers=1, work_dir=tmp_path / "work",
    )


def test_a_pool_too_small_for_a_deck_is_left_out_of_both_sides(config, forge, capsys):
    """The two decks of each other pool stay paired: a pool's scorer deck wins
    only against its own pool's forge-best deck, so the wins are the diagonal."""
    results = run_scorer_playtest(config)

    assert "Skipping 1 of 3 pools" in capsys.readouterr().out
    assert (results.n_pools, results.n_matches) == (2, 4)
    assert results.scorer_deck_match_win_rates == [0.5, 0.5]
    lines = (config.work_dir / "playtest-matches-0.txt").read_text(encoding="utf-8").splitlines()
    sides = [tuple(deck[0] for deck in line.split(";")) for line in lines]
    assert sides == [("p", "p"), ("p", "r"), ("r", "p"), ("r", "r")]


@pytest.mark.parametrize("set_code, asked", [
    (None, ["--one-random-set"]), ("RVR", ["--set", "RVR"]),
])
def test_the_pools_come_from_the_set_asked_for_or_one_the_worker_draws(
    config, forge, set_code, asked,
):
    config.set_code = set_code
    run_scorer_playtest(config)
    assert forge.pool_args == [
        *asked, "--size", "3", "--pools-path", str(config.work_dir / "pools")]


def test_a_scorer_trained_with_its_card_encoder_is_playtested_like_any_other(config, forge):
    """Its checkpoint also holds the encoder, which decks built from stored
    embeddings have no use for."""
    encoder = CardPriceTransformerModel(TransformerConfig(
        d_model=16, n_layers=1, n_heads=2, ff_dim=32, max_seq_len=8, vocab_size=32, dropout=0.0,
    ))
    save_scorer_checkpoint(
        config.checkpoint, tiny_scorer(), encoder, epoch=3, best_scorer_accuracy=0.7,
        training_config={"lr": 1e-5, "card_encoder_lr": 1e-7},
    )
    assert run_scorer_playtest(config).n_matches == 4
