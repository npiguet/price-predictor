"""``--card-embeddings-path``: where ``encode-cards`` writes the ``.npz`` card
embeddings and where every reader of them looks; unset, beside the cards.

The run-manifest table is read from the package's private ``_main``: what a
command's ``run.json`` would list is not reachable without running it."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sealed.infrastructure.command_line import build_parser
from sealed.infrastructure.command_line._main import RUN_MANIFESTS

_CARDS = "output/sealed/gen1/converted/cardsfolder"
_CACHE = "output/sealed/gen1/cache/2026-11-15-encoder"

_TRAIN_SCORER = ["train-scorer", "--cards-path", _CARDS, "--outcomes-path", "o.txt",
                 "--checkpoint-dir", "run"]
_TRAIN_SCORER_USE_CASE = "sealed.application.train_scorer.TrainScorerUseCase"


def _config_of(monkeypatch, argv, use_case):
    """The config the command hands its use case, which is not run."""
    module, _, name = use_case.rpartition(".")
    seen = []
    monkeypatch.setattr(f"{module}.{name}.execute",
                        lambda _self, config: seen.append(config) or 0)
    args = build_parser().parse_args(argv)
    assert args.func(args) == 0
    return seen[0]


@pytest.mark.parametrize("extra", [[], ["--card-embeddings-path", _CACHE]])
def test_train_scorer_reads_the_embeddings_where_the_flag_says(monkeypatch, extra):
    config = _config_of(monkeypatch, [*_TRAIN_SCORER, *extra], _TRAIN_SCORER_USE_CASE)
    assert config.cards_path == Path(_CARDS)
    assert config.card_embeddings_path == (Path(_CACHE) if extra else None)


@pytest.mark.parametrize("extra", [[], ["--card-embeddings-path", _CACHE]])
def test_the_playtest_reads_the_embeddings_where_the_flag_says(monkeypatch, extra):
    seen = []
    monkeypatch.setattr("sealed.application.playtest_scorer.run_scorer_playtest", seen.append)
    args = build_parser().parse_args(
        ["playtest-scorer", "--checkpoint", "s.pt", "--cards-path", _CARDS, *extra])
    assert args.func(args) == 0
    (config,) = seen
    assert config.cards.cards_dir == Path(_CARDS)
    assert config.cards.embeddings_dir == Path(_CACHE if extra else _CARDS)


#: The commands that build decks: argv, and the builder each makes.
_DECK_COMMANDS = {
    "build-decks": (["--checkpoint", "s.pt"], "searching"),
    "pick-decks": (["--picker-checkpoint", "p.pt"], "picking"),
}


@pytest.mark.parametrize("extra", [[], ["--card-embeddings-path", _CACHE]])
@pytest.mark.parametrize("command", sorted(_DECK_COMMANDS))
def test_a_builder_looks_for_the_embeddings_where_the_flag_says(
    monkeypatch, tmp_path, command, extra,
):
    argv, method = _DECK_COMMANDS[command]
    made_over = []
    monkeypatch.setattr("sealed.infrastructure.checkpoints.load_scorer", lambda *_args: None)
    monkeypatch.setattr(
        f"sealed.application.deck_building.Builder.{method}",
        lambda _model, cards, *_settings: made_over.append(cards),
    )
    monkeypatch.setattr("sealed.application.deck_building.generate_decks", lambda *_args: [])
    pools = tmp_path / "pools.txt"
    pools.write_text("RVR;a|b\n", encoding="utf-8")
    args = build_parser().parse_args([
        command, "--pools-path", str(pools), "--label", "x", "--cards-path", _CARDS,
        "--output", str(tmp_path / "decks.txt"), *argv, *extra])
    assert args.func(args) == 0
    (cards,) = made_over
    assert cards.cards_dir == Path(_CARDS)
    assert cards.embeddings_dir == Path(_CACHE if extra else _CARDS)


def test_train_picker_reads_the_embeddings_where_the_flag_says(monkeypatch, tmp_path):
    scorer = tmp_path / "scorer.pt"
    scorer.write_bytes(b"")
    config = _config_of(
        monkeypatch,
        ["train-picker", "--pools-path", "p.txt", "--scorer-checkpoint", str(scorer),
         "--cards-path", _CARDS, "--card-embeddings-path", _CACHE,
         "--checkpoint-dir", "run"],
        "sealed.application.train_picker.TrainPickerUseCase",
    )
    assert config.card_embeddings_path == Path(_CACHE)


#: The entry every resumed trainer must find recorded in its checkpoint.
_SPLIT = {"validation_fraction": 0.1}


def _resumed_config(monkeypatch, command: str, checkpoint: SimpleNamespace):
    """The config ``command`` hands its use case when resumed from ``checkpoint``."""
    monkeypatch.setattr(
        "sealed.infrastructure.checkpoints.load_training_checkpoint",
        lambda _path, _model_cls: checkpoint,
    )
    use_case = {
        "train-scorer": "sealed.application.train_scorer.TrainScorerUseCase",
        "train-picker": "sealed.application.train_picker.TrainPickerUseCase",
    }[command]
    return _config_of(monkeypatch, [command, "--resume", "run/latest.pt"], use_case)


def test_a_resumed_scorer_run_keeps_the_embeddings_it_ran_on(monkeypatch):
    recorded = {
        "outcomes_path": "o.txt", "cards_path": _CARDS, "checkpoint_dir": "run",
        "card_embeddings_path": _CACHE, "card_encoder_lr": 0.0, **_SPLIT,
    }
    config = _resumed_config(
        monkeypatch, "train-scorer", SimpleNamespace(training_config=recorded, phase="A"),
    )
    assert config.card_embeddings_path == Path(_CACHE)


def test_a_resumed_picker_run_keeps_the_embeddings_it_ran_on(monkeypatch, tmp_path):
    scorer = tmp_path / "scorer.pt"
    scorer.write_bytes(b"")
    recorded = {
        "pools_path": "p.txt", "scorer_checkpoint": str(scorer), "cards_path": _CARDS,
        "checkpoint_dir": "run", "card_embeddings_path": _CACHE, **_SPLIT,
    }
    config = _resumed_config(
        monkeypatch, "train-picker", SimpleNamespace(training_config=recorded),
    )
    assert config.card_embeddings_path == Path(_CACHE)


class TestEncodeCardsWritesWhereTheFlagSays:
    def _args(self, *extra):
        return build_parser().parse_args([
            "encode-cards", "--cards-path", _CARDS, "--vocab-path", "vocab.txt",
            "--encoder-checkpoint", "e.pt", *extra,
        ])

    def test_the_run_directory_is_the_embeddings_tree_made_for_it(self):
        args = self._args("--card-embeddings-path", _CACHE)
        writes = RUN_MANIFESTS["encode-cards"]
        assert writes.run_dir(args) == Path(_CACHE)
        assert writes.create(args) is True
        assert Path(_CARDS) in writes.input_paths(args)

    def test_unset_it_records_in_the_cards_tree_and_creates_nothing(self):
        args = self._args()
        writes = RUN_MANIFESTS["encode-cards"]
        assert args.card_embeddings_path is None
        assert writes.run_dir(args) == Path(_CARDS)
        assert writes.create(args) is False

    @pytest.mark.parametrize("command", [
        "build-decks", "pick-decks", "playtest-scorer", "train-scorer", "train-picker",
    ])
    def test_every_reader_lists_the_embeddings_it_read(self, command):
        argv = {
            "build-decks": ["--pools-path", "p", "--label", "x", "--checkpoint", "s.pt",
                            "--output", "d.txt"],
            "pick-decks": ["--pools-path", "p", "--label", "x", "--picker-checkpoint",
                           "p.pt", "--output", "d.txt"],
            "playtest-scorer": ["--checkpoint", "s.pt", "--work-dir", "w"],
            "train-scorer": ["--outcomes-path", "o.txt", "--checkpoint-dir", "run"],
            "train-picker": ["--pools-path", "p", "--scorer-checkpoint", "s.pt",
                             "--checkpoint-dir", "run"],
        }.get(command, [])
        args = build_parser().parse_args(
            [command, *argv, "--cards-path", _CARDS, "--card-embeddings-path", _CACHE])
        assert Path(_CACHE) in RUN_MANIFESTS[command].input_paths(args)


def _encode_one_card(tmp_path, monkeypatch, *extra) -> list[str]:
    """Run ``encode-cards`` over a tree of one card; the embeddings it left."""
    cards = tmp_path / "cardsfolder"
    (cards / "a").mkdir(parents=True)
    (cards / "a" / "card_a.txt").write_text("type: creature", encoding="utf-8")

    monkeypatch.setattr("sealed.infrastructure.checkpoints.load_card_encoder", _stub_encoder)
    monkeypatch.setattr("price_predictor.infrastructure.tokenizer_store.load_tokenizer",
                        lambda _path: object())
    monkeypatch.setattr(
        "sealed.domain.card_encoder.CardEncoder",
        lambda *_args, **_kwargs: SimpleNamespace(
            encode=lambda _text: np.zeros(4, dtype=np.float32)),
    )
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n", encoding="utf-8")
    encoder = tmp_path / "encoder.pt"
    encoder.write_bytes(b"")
    args = build_parser().parse_args([
        "encode-cards", "--encoder-checkpoint", str(encoder), "--vocab-path", str(vocab),
        "--cards-path", str(cards), *extra,
    ])
    assert args.func(args) == 0
    return [p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.npz")]


def test_encode_cards_writes_the_embeddings_into_the_flag_s_tree(tmp_path, monkeypatch, capsys):
    """End to end: the cards tree gains nothing, and the tree written is named."""
    cache = tmp_path / "cache"
    written = _encode_one_card(tmp_path, monkeypatch, "--card-embeddings-path", str(cache))
    assert written == ["cache/a/card_a.npz"]
    assert capsys.readouterr().out.splitlines()[:2] == [
        f"Encoding cards in {tmp_path / 'cardsfolder'}", f"Writing their embeddings to {cache}",
    ]


def test_unset_encode_cards_writes_beside_the_cards_and_names_no_other_tree(
    tmp_path, monkeypatch, capsys,
):
    assert _encode_one_card(tmp_path, monkeypatch) == ["cardsfolder/a/card_a.npz"]
    assert "Writing their embeddings to" not in capsys.readouterr().out


def _stub_encoder(_path):
    class _Config:
        max_seq_len = 8
        pooled_dim = 4

    class _Model:
        config = _Config()

        def eval(self):
            return self

    return _Model()
