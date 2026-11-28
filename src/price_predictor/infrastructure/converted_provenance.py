"""The conversion record on disk: written by ``convert``, read by every
collecting command (the rule in
:mod:`price_predictor.domain.converted_provenance`).

``convert`` keeps its record in the ``run.json`` of its run directory, the
``converted/`` directory holding both trees (or the card tree itself when the
two are not siblings). A collector names a converted tree, so the record is
looked for in that tree's ``run.json``, then in its parent's: the first of
the two whose invocations record a conversion is the tree's. There is no
other fallback: a tree converted before the record existed is refused.

The connector JAR's Forge commit is the sibling checkout's HEAD when the
connector was built (``forge-connector/pom.xml``, manifest attribute
``Forge-Commit``): it names the Forge the JAR links against only when Forge
was installed from that same HEAD before the connector (the build order).
The workers read card scripts from the sibling Forge checkout's working tree
at run time, so a collection requires that checkout to still be at the JAR's
commit, and its scripts to be the ones the tree was converted from (their
digest, :func:`script_digest`). The JAR's ``Collection-Version`` names what
its records hold; a collection records it beside the conversion.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from price_predictor.domain.converted_provenance import (
    COLLECTION_VERSION_MEMBER,
    CONVERSION_MEMBER,
    REBUILD_CONNECTOR,
    Conversion,
    ConversionRefused,
    latest_conversion,
    manifest_collection_version,
    manifest_forge_commit,
    require_checkout_at_jar_commit,
    require_same_connector_code,
    require_same_scripts,
)
from price_predictor.infrastructure.run_manifest import MANIFEST_NAME, annotate_run, git_output

logger = logging.getLogger(__name__)

#: The suffix of the provenance sidecar beside each converted file.
SIDECAR_SUFFIX = ".provenance.json"
#: The source trees ``convert`` writes, as the sidecars' keys name them.
CARD_TREE = "cardsfolder"
TOKEN_TREE = "tokenscripts"
#: The suffix of a Forge card or token script.
SCRIPT_SUFFIX = ".txt"
#: The archive Forge's card reader reads instead of a card tree's scripts
#: when the tree holds one (``CardStorageReader``).
CARD_ARCHIVE = "cardsfolder.zip"


def sidecar_paths(folder: Path) -> list[Path]:
    """Every sidecar under ``folder``, recursively, in path order so every
    walk over a tree visits it the same way."""
    return sorted(Path(folder).rglob(f"*{SIDECAR_SUFFIX}"))


def sidecar_digest(roots: Mapping[str, Path]) -> str:
    """sha256 over every sidecar under ``roots`` (``tree -> folder``), by
    tree, relative path and size, sorted: cheap enough for tens of thousands
    of files, and moved by a reconversion that changes any sidecar's size."""
    digest = hashlib.sha256()
    for tree, root in sorted(roots.items()):
        for path in sidecar_paths(Path(root)):
            relative = path.relative_to(root).as_posix()
            digest.update(f"{tree}/{relative}:{path.stat().st_size}\n".encode())
    return digest.hexdigest()


def script_digest(roots: Mapping[str, Path]) -> str:
    """sha256 over every card script under ``roots`` (``tree -> folder``, a
    missing folder holding none): each script's tree, relative path, size and
    content, sorted. One definition for ``convert``, which reads its source
    trees before the JVM starts and after it ends, and every collection,
    which reads the scripts its workers will play."""
    digest = hashlib.sha256()
    for tree, root in sorted(roots.items()):
        for relative, path in _scripts(Path(root)):
            content = path.read_bytes()
            digest.update(f"{tree}/{relative}:{len(content)}\n".encode())
            digest.update(content)
    return digest.hexdigest()


def _scripts(root: Path) -> list[tuple[str, Path]]:
    """Every script under ``root`` by its relative path, sorted; none for a
    missing ``root``."""
    if not root.is_dir():
        return []
    return sorted(
        (path.relative_to(root).as_posix(), path)
        for path in root.rglob(f"*{SCRIPT_SUFFIX}") if path.is_file()
    )


def checkout_scripts(forge: Path) -> dict[str, Path]:
    """``tree -> folder`` of the scripts the workers read from the Forge
    checkout ``forge``: ``forge-gui/res/cardsfolder`` and ``tokenscripts``,
    the trees ``convert`` reads by default."""
    res = Path(forge) / "forge-gui" / "res"
    return {CARD_TREE: res / CARD_TREE, TOKEN_TREE: res / TOKEN_TREE}


def forge_checkout(forge_dir: Path) -> tuple[str | None, bool]:
    """The Forge checkout's full HEAD (None when it is no checkout) and
    whether its working tree has uncommitted changes to tracked files."""
    head = git_output(Path(forge_dir), "rev-parse", "HEAD")
    if head is None:
        return None, False
    status = git_output(Path(forge_dir), "status", "--porcelain", "--untracked-files=no")
    return head, bool(status)


def scripts_checkout(*script_paths: Path) -> tuple[str | None, bool]:
    """The one Forge checkout holding ``script_paths`` (the card and token
    scripts a conversion reads): its full HEAD (None when they sit in no
    checkout) and whether its working tree is dirty. Refused, naming both,
    when the paths sit in two checkouts."""
    roots = {
        Path(root).resolve(): path for path in script_paths
        if (root := git_output(Path(path), "rev-parse", "--show-toplevel"))
    }
    if len(roots) > 1:
        raise ConversionRefused(
            "the card and token scripts sit in two Forge checkouts "
            f"({', '.join(str(root) for root in roots)}): one commit cannot name both"
        )
    return forge_checkout(next(iter(roots))) if roots else (None, False)


def read_conversion(tree: Path) -> Conversion:
    """The conversion ``tree`` comes from; :class:`ConversionRefused` naming
    the paths looked at when neither records one."""
    candidates = [Path(tree) / MANIFEST_NAME, Path(tree).parent / MANIFEST_NAME]
    for manifest in candidates:
        conversion = latest_conversion(read_document(manifest), manifest)
        if conversion is not None:
            return conversion
    raise ConversionRefused(
        f"the converted tree {tree} names no conversion: neither "
        f"{' nor '.join(str(path) for path in candidates)} records one "
        f"(the '{CONVERSION_MEMBER}' member convert writes). Reconvert it with "
        "'python -m price_predictor convert'"
    )


def read_document(manifest: Path) -> dict[str, Any]:
    try:
        document = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return document if isinstance(document, dict) else {}


def _jar_manifest(jar: Path) -> str:
    """The connector JAR's manifest text; refused, naming the JAR, when it
    cannot be read."""
    try:
        with zipfile.ZipFile(jar) as archive:
            return archive.read("META-INF/MANIFEST.MF").decode("utf-8", errors="replace")
    except (OSError, KeyError, zipfile.BadZipFile) as error:
        raise ConversionRefused(
            f"rebuild the connector: its JAR {jar} cannot be read ({error}); {REBUILD_CONNECTOR}"
        ) from error


def connector_forge_commit(jar: Path) -> str:
    """The Forge commit the connector JAR's manifest names; refused, naming
    the JAR, when it names none."""
    return _named(jar, manifest_forge_commit(_jar_manifest(jar)), (
        "Forge commit in its manifest, so it was built before the commit was "
        "recorded or without git"
    ))


def connector_collection_version(jar: Path) -> int:
    """The collection version the connector JAR's manifest names; refused,
    naming the JAR, when it names none."""
    return _named(jar, manifest_collection_version(_jar_manifest(jar)), (
        "Collection-Version in its manifest, so it was built before the version "
        "was recorded"
    ))


def _named[T](jar: Path, value: T | None, missing: str) -> T:
    """``value``, read from ``jar``'s manifest; refused, saying it names no
    ``missing``, when it is None."""
    if value is None:
        # "rebuild the connector" first: run.json's outcome keeps 300 characters.
        raise ConversionRefused(
            f"rebuild the connector: its JAR {jar} names no {missing}; {REBUILD_CONNECTOR}"
        )
    return value


#: The connector classes that write the sidecars a conversion holds (and their
#: nested classes): the key format, the trait listing and its renderer, and the
#: converter that drives them. The collection-time resolver that joins a record
#: against those sidecars (``ProvenanceResolver`` and its helpers) is left out:
#: a fix there changes no sidecar, so it needs no new conversion.
_KEY_CODE = re.compile(
    r"com/pricepredictor/connector/(?:effects/(?:ProvenanceKey|ProvenanceRecorder"
    r"|ProvenanceSidecar|TraitKind|TraitScript|GrantedTraits)"
    r"|BatchConverter|FaceParser|ConvertMain)(?:\$[^/]*)?\.class"
)


def connector_digest(jar: Path) -> str:
    """sha256 over the name and CRC of each key-code class in the connector
    JAR (:data:`_KEY_CODE`): moved by a change to the code that decides keys,
    not by a rebuild or a change elsewhere in the connector. Refused, naming
    the JAR, when it cannot be read."""
    try:
        with zipfile.ZipFile(jar) as archive:
            entries = sorted(
                (info.filename, info.CRC) for info in archive.infolist()
                if _KEY_CODE.fullmatch(info.filename)
            )
    except (OSError, zipfile.BadZipFile) as error:
        raise ConversionRefused(f"the connector JAR {jar} cannot be read ({error})") from error
    digest = hashlib.sha256()
    for name, crc in entries:
        digest.update(f"{name}:{crc:08x}\n".encode())
    return digest.hexdigest()


def trees_conversion(trees: Iterable[Path]) -> Conversion:
    """The one conversion ``trees`` come from; refused when a tree names none
    or they name two. Nothing is checked against the JAR or the checkout."""
    conversions = {conversion.manifest: conversion for conversion in map(read_conversion, trees)}
    if len(conversions) != 1:
        raise ConversionRefused(
            "the converted trees come from "
            + (f"{len(conversions)} conversions ({', '.join(map(str, conversions))}); "
               "name the trees of one" if conversions else "no conversion: name a tree")
        )
    return next(iter(conversions.values()))


def collection_conversion(
    trees: Iterable[Path], *, jar: Path | None = None, forge: Path | None = None,
) -> Conversion:
    """The one conversion ``trees`` come from, checked against the connector
    JAR and the Forge checkout the workers read their scripts from (by
    default the ones the workers run), with the JAR's collection version:
    refused when a tree names none, when they name two, when the JAR names
    no Forge commit or no collection version, when its key code differs from
    the conversion's, when the checkout is at another commit than the JAR's
    or is no checkout, and when its card scripts are not the ones converted.
    A conversion from a dirty checkout, or a dirty checkout now, is warned
    about, not refused; the result records whether the checkout is dirty."""
    conversion = trees_conversion(trees)
    jar = _connector_jar() if jar is None else Path(jar)
    jar_commit = connector_forge_commit(jar)
    version = connector_collection_version(jar)
    if conversion.connector_digest:
        require_same_connector_code(conversion, connector_digest(jar), jar)
    conversion = _checked_against_checkout(conversion, jar_commit, jar, forge)
    if conversion.forge_dirty:
        logger.warning(
            "The converted tree %s was converted from a Forge checkout with uncommitted "
            "changes: commit %s does not pin the scripts it converted",
            conversion.run, conversion.forge_commit,
        )
    return replace(conversion, collection_version=version)


def _checked_against_checkout(
    conversion: Conversion, jar_commit: str, jar: Path, forge: Path | None,
) -> Conversion:
    """``conversion`` with whether the checkout the workers read scripts from
    (``forge``, by default ``forge_dir()``: Forge's ``findForgeDir`` resolves
    the sibling ``forge`` of the workers' working directory) is dirty; refused
    when it is at another commit than the JAR's, or its card scripts are not
    the ones ``conversion`` converted."""
    from price_predictor.infrastructure.forge_classpath import forge_dir

    forge = forge_dir() if forge is None else Path(forge)
    commit, dirty = forge_checkout(forge)
    require_checkout_at_jar_commit(commit, jar_commit, forge, jar)
    require_same_scripts(conversion, workers_script_digest(forge), forge)
    if dirty:
        logger.warning(
            "The Forge checkout %s has uncommitted changes to tracked files: commit %s "
            "does not pin the card scripts the workers read",
            forge, commit,
        )
    return replace(conversion, checkout_dirty=dirty)


def workers_script_digest(forge: Path) -> str:
    """The :func:`script_digest` of the scripts the workers read from the
    Forge checkout ``forge``; refused when its card tree holds
    :data:`CARD_ARCHIVE`, which Forge's card reader reads instead of the
    scripts beside it."""
    roots = checkout_scripts(forge)
    archive = roots[CARD_TREE] / CARD_ARCHIVE
    if archive.exists():
        raise ConversionRefused(
            f"the Forge card tree holds {archive}, which the workers read instead of "
            "the card scripts beside it, so no conversion names what they play; remove it"
        )
    return script_digest(roots)


def _connector_jar() -> Path:
    from price_predictor.infrastructure.forge_classpath import resolve_connector_jar

    try:
        return resolve_connector_jar()
    except FileNotFoundError as error:
        raise ConversionRefused(str(error)) from error


def record_conversion(run_dir: Path, conversion: Conversion) -> None:
    """Keep ``conversion`` in ``run_dir``'s ``run.json`` entry as
    ``conversion`` (:meth:`Conversion.recorded`), and the collection version
    it was checked at beside it as ``collection_version``."""
    annotate_run(run_dir, **{
        CONVERSION_MEMBER: conversion.recorded(),
        COLLECTION_VERSION_MEMBER: conversion.collection_version,
    })
