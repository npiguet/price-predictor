"""``convert``'s side of the record: what it converted from, read before and
after it runs, and what it left, kept in its ``run.json`` entry."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from pathlib import Path

from forge_runner.conversion_record._rules import CONVERSION_MEMBER, ConversionRefused
from forge_runner.conversion_record._trees import (
    CARD_TREE,
    TOKEN_TREE,
    connector_digest,
    script_digest,
    scripts_checkout,
    sidecar_digest,
)
from forge_runner.jvm import resolve_connector_jar
from run_files.run_manifest import annotate_run

logger = logging.getLogger(__name__)

#: ``ConvertMain``'s exit when it refused before touching either tree
#: (``ExitCode.BAD_CONFIG``: a flag, an unsafe or occupied output tree).
_UNTOUCHED_EXIT = 2


def convert_and_record(
    convert: Callable[[], int], run_dir: Path,
    sources: tuple[Path, Path], outputs: tuple[Path, Path],
) -> int:
    """Run ``convert`` and keep the conversion it left as ``conversion`` in the
    ``run.json`` entry of the command running in ``run_dir``; the exit code.

    ``sources`` and ``outputs`` are each the card tree, then the token tree.
    The Forge commit of the checkout holding ``sources`` and the digest of its
    scripts are read before ``convert`` runs; scripts in two checkouts are
    refused then, exit 2. ``convert`` returns 0 once it finished whole, 2 when
    it touched neither tree, anything else when it may have changed them. The
    record is:

    - whole after 0: the commit, the scripts' digest, the sidecars' digest
      over ``outputs`` and the connector's key-code digest;
    - ``null`` after 0 when the scripts changed while it ran (exit 1), after
      any other code but 2, and after a Ctrl-C, which is raised again;
    - left out after 2.
    """
    scripts = {CARD_TREE: sources[0], TOKEN_TREE: sources[1]}
    try:
        commit, dirty = scripts_checkout(*sources)
    except ConversionRefused as refusal:
        logger.error("%s", refusal)
        return _UNTOUCHED_EXIT
    before = script_digest(scripts)
    try:
        code = convert()
    except KeyboardInterrupt:
        _record(run_dir, None)
        raise
    if code == 0 and not _unchanged(scripts, before):
        code = 1
    if code == 0:
        _record(run_dir, {
            "forge_commit": commit, "forge_dirty": dirty, "script_digest": before,
            "sidecar_digest": sidecar_digest({CARD_TREE: outputs[0], TOKEN_TREE: outputs[1]}),
            "connector_digest": _connector_digest(),
        })
    elif code != _UNTOUCHED_EXIT:
        _record(run_dir, None)
    return code


def _record(run_dir: Path, conversion: dict | None) -> None:
    annotate_run(run_dir, **{CONVERSION_MEMBER: conversion})


def _unchanged(scripts: Mapping[str, Path], before: str) -> bool:
    """Whether the scripts still have the digest ``before``; says so when not."""
    after = script_digest(scripts)
    if after != before:
        logger.error(
            "scripts: before %s, after %s: the card scripts changed while convert read "
            "them, so the trees are no one conversion; reconvert with --replace",
            before, after,
        )
    return after == before


def _connector_digest() -> str:
    """The connector JAR's key-code digest, empty when no JAR is built."""
    try:
        return connector_digest(resolve_connector_jar())
    except (FileNotFoundError, ConversionRefused):
        return ""
