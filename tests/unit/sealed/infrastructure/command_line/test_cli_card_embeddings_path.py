"""``--card-embeddings-path``: where ``encode-cards`` writes the ``.npz`` card
embeddings and where every reader of them looks; unset, beside the cards.

The run-manifest table is read from the package's private ``_main``: what a
command's ``run.json`` would list is not reachable without running it."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from sealed.infrastructure.command_line import build_parser
from sealed.infrastructure.command_line._main import RUN_MANIFESTS

_CARDS = "output/sealed/gen1/converted/cardsfolder"
_CACHE = "output/sealed/gen1/cache/2026-11-15-encoder"

#: Each reader: its argv (without the flag) and the use case run.
_READERS = {
    "build-decks": (
        ["build-decks", "--pools-path", "p.txt", "--label", "x", "--cards-path", _CARDS,
         "--checkpoint", "s.pt", "--output", "d.txt"],
        "sealed.application.build_decks.BuildDecksUseCase",
    ),
    "pick-decks": (
        ["pick-decks", "--pools-path", "p.txt", "--label", "x", "--cards-path", _CARDS,
         "--picker-checkpoint", "p.pt", "--output", "d.txt"],
        "sealed.application.pick_decks.PickDecksUseCase",
    ),
    "playtest-scorer": (
        ["playtest-scorer", "--checkpoint", "s.pt", "--cards-path", _CARDS],
        "sealed.application.playtest_scorer.ScorerPlaytestUseCase",
    ),
    "train-scorer": (
        ["train-scorer", "--cards-path", _CARDS, "--outcomes-path", "o.txt",
         "--checkpoint-dir", "run"],
        "sealed.application.train_scorer.TrainScorerUseCase",
    ),
}


def _config_of(monkeypatch, argv, use_case):
    """The config the command hands its use case, which is not run."""
    module, _, name = use_case.rpartition(".")
    seen = []
    monkeypatch.setattr(f"{module}.{name}.execute",
                        lambda _self, config: seen.append(config) or 0)
    args = build_parser().parse_args(argv)
    assert args.func(args) == 0
    return seen[0]


@pytest.mark.parametrize("command", sorted(_READERS))
def test_a_reader_looks_for_the_embeddings_where_the_flag_says(monkeypatch, command):
    argv, use_case = _READERS[command]
    config = _config_of(monkeypatch, [*argv, "--card-embeddings-path", _CACHE], use_case)
    assert config.card_embeddings_path == Path(_CACHE)
    assert config.cards_path == Path(_CARDS)


@pytest.mark.parametrize("command", sorted(_READERS))
def test_unset_a_reader_looks_beside_the_cards(monkeypatch, command):
    argv, use_case = _READERS[command]
    assert _config_of(monkeypatch, argv, use_case).card_embeddings_path is None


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


def test_a_resumed_scorer_run_keeps_the_embeddings_it_ran_on(monkeypatch):
    from sealed.infrastructure.checkpoints import ScorerStore

    recorded = {
        "outcomes_path": "o.txt", "cards_path": _CARDS, "checkpoint_dir": "run",
        "card_embeddings_path": _CACHE, "card_encoder_lr": 0.0, **_SPLIT,
    }
    monkeypatch.setattr(
        ScorerStore, "load_checkpoint",
        lambda _self, _path: SimpleNamespace(training_config=recorded, encoder_state_dict=None),
    )
    config = _config_of(
        monkeypatch, ["train-scorer", "--resume", "run/latest.pt"],
        "sealed.application.train_scorer.TrainScorerUseCase",
    )
    assert config.card_embeddings_path == Path(_CACHE)


def test_a_resumed_picker_run_keeps_the_embeddings_it_ran_on(monkeypatch, tmp_path):
    from sealed.infrastructure.checkpoints import PickerStore

    scorer = tmp_path / "scorer.pt"
    scorer.write_bytes(b"")
    recorded = {
        "pools_path": "p.txt", "scorer_checkpoint": str(scorer), "cards_path": _CARDS,
        "checkpoint_dir": "run", "card_embeddings_path": _CACHE, **_SPLIT,
    }
    monkeypatch.setattr(
        PickerStore, "load_checkpoint",
        lambda _self, _path: SimpleNamespace(training_config=recorded),
    )
    config = _config_of(
        monkeypatch, ["train-picker", "--resume", "run/latest.pt"],
        "sealed.application.train_picker.TrainPickerUseCase",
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


def test_encode_cards_writes_the_embeddings_into_the_flag_s_tree(tmp_path, monkeypatch):
    """End to end through ``run_encode_cards``: the cards tree gains nothing."""
    from sealed.application import encode_cards

    cards = tmp_path / "cardsfolder"
    (cards / "a").mkdir(parents=True)
    (cards / "a" / "card_a.txt").write_text("type: creature", encoding="utf-8")
    cache = tmp_path / "cache"
    seen = []

    def execute(_self, config, encoder, cards_tree, progress=None):
        seen.extend(cards_tree.embedding_slots())
        return encode_cards.EncodeCardsResult(processed=1, skipped=0, errors=[])

    monkeypatch.setattr(encode_cards.EncodeCardsUseCase, "execute", execute)
    monkeypatch.setattr("sealed.infrastructure.checkpoints.load_card_encoder", _stub_encoder)
    monkeypatch.setattr("price_predictor.infrastructure.tokenizer_store.load_tokenizer",
                        lambda _path: object())
    monkeypatch.setattr("sealed.domain.card_encoder.CardEncoder",
                        lambda *_args, **_kwargs: object())
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n", encoding="utf-8")
    encoder = tmp_path / "encoder.pt"
    encoder.write_bytes(b"")
    args = build_parser().parse_args([
        "encode-cards", "--encoder-checkpoint", str(encoder), "--vocab-path", str(vocab),
        "--cards-path", str(cards), "--card-embeddings-path", str(cache),
    ])
    assert args.func(args) == 0
    assert seen == [(cards / "a" / "card_a.txt", cache / "a" / "card_a.npz")]


def _stub_encoder(_path):
    class _Model:
        def eval(self):
            return self

    class _Config:
        max_seq_len = 8
        pooled_dim = 4

    return _Model(), _Config()
