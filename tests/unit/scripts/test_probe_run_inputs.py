"""A probe run's ``run.json`` lists what it takes from its checkpoint or its
corpus manifest, not only the flags it was given."""

from __future__ import annotations

import argparse
from pathlib import Path

from effect_embedding_probes import common as embedding
from effect_embedding_probes import manifest_inputs
from effect_knowledge_probes import run

from tests.unit.effects.infrastructure.test_cli_required_paths import (
    _checkpoint,
    _corpus_recording_variants,
)

_VARIANTS = "output/effects/gen3/inputs/recorded-variants"


def test_the_freeze_lists_the_variant_tree_its_corpus_manifest_records(tmp_path: Path):
    corpus = _corpus_recording_variants(tmp_path, _VARIANTS)
    args = run.parse_args(["--freeze-probe-set", "--corpus", str(corpus), "--reports-dir", "r"])

    inputs = run._freeze_inputs(args)

    assert corpus in inputs and Path(_VARIANTS) in inputs


def test_a_knowledge_probe_run_lists_what_its_checkpoint_records(tmp_path: Path):
    corpus = _corpus_recording_variants(tmp_path, _VARIANTS)
    checkpoint, vocab, keywords = _checkpoint(tmp_path, corpus)
    args = run.parse_args(["--checkpoint", str(checkpoint), "--abilities-root", "cache",
                           "--reports-dir", "r"])

    inputs = run._probe_inputs(args)

    assert {checkpoint, vocab, keywords, corpus, Path(_VARIANTS), Path("cache")} <= set(inputs)


def test_an_embedding_probe_run_lists_what_its_checkpoint_records(tmp_path: Path):
    corpus = _corpus_recording_variants(tmp_path, _VARIANTS)
    checkpoint, vocab, keywords = _checkpoint(tmp_path, corpus)
    args = embedding.add_probe_arguments(argparse.ArgumentParser()).parse_args(
        ["--checkpoint", str(checkpoint), "--abilities-root", "cache", "--reports-dir", "r"])

    inputs = manifest_inputs.battery_inputs(args)

    assert {checkpoint, vocab, keywords, corpus, Path(_VARIANTS), Path("cache")} <= set(inputs)
