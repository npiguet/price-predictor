"""The conversion a converted tree comes from.

An effect record names its abilities by provenance keys, which join against
the sidecars of the converted tree the collection played over, by trait
numbers the Forge scripts and engine decide. ``convert`` records in its
``run.json`` the Forge commit it converted at, a digest of the card scripts it
read, a digest of the sidecars it wrote and a digest of the connector's key
code (:data:`CONVERSION_MEMBER`, one per invocation that changed the tree);
every collecting command reads that record from the tree it is given and
refuses card scripts on disk other than the ones converted, or a connector
JAR whose key code differs, so a shard is never collected against keys of
another conversion. A record without the connector's digest is not compared
on it; one without the script digest is refused.

What a collected record holds, and how it is keyed, is the connector JAR's
collection version (:data:`MANIFEST_VERSION_ATTRIBUTE`), which every
collecting command keeps beside its conversion as
:data:`COLLECTION_VERSION_MEMBER`: a records directory holds one conversion's
sidecars and connector key code, at one collection version.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

#: The invocation member of the convert's ``run.json`` holding its record:
#: ``{"forge_commit", "forge_dirty", "script_digest", "sidecar_digest",
#: "connector_digest"}`` once it finished whole, ``null`` once it may have
#: changed the tree without finishing.
CONVERSION_MEMBER = "conversion"
#: The invocation member of a collecting command's ``run.json`` holding the
#: collection version of the connector JAR it checked, beside its conversion.
COLLECTION_VERSION_MEMBER = "collection_version"
#: The connector JAR's manifest attribute naming the Forge commit it was built at.
MANIFEST_COMMIT_ATTRIBUTE = "Forge-Commit"
#: The connector JAR's manifest attribute naming its collection version
#: (``effects.collection.version`` in ``forge-connector/pom.xml``).
MANIFEST_VERSION_ATTRIBUTE = "Collection-Version"
#: The build that writes them.
REBUILD_CONNECTOR = "mvn -f forge-connector/pom.xml install -DskipTests"

_FULL_COMMIT = re.compile(r"[0-9a-f]{40}")
_MANIFEST_VERSION = re.compile(r"[1-9][0-9]{0,8}")


class ConversionRefused(Exception):
    """A collection that cannot name the conversion its keys join against,
    or whose scripts, connector or records are not that conversion's."""


def is_full_commit(value: Any) -> bool:
    """Whether ``value`` is a full 40-hex git commit."""
    return isinstance(value, str) and _FULL_COMMIT.fullmatch(value) is not None


def collection_version(value: Any) -> int | None:
    """``value`` as a collection version, a positive integer; None for
    anything else (absent, a string, a boolean)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


@dataclass(frozen=True)
class Conversion:
    """One finished conversion, as its ``run.json`` records it."""

    #: The convert's ``run.json`` it was read from.
    manifest: Path
    forge_commit: str
    #: True when the Forge checkout had uncommitted changes to tracked files,
    #: so the commit does not pin the scripts converted.
    forge_dirty: bool
    sidecar_digest: str
    #: True when the Forge checkout the workers read their scripts from has
    #: uncommitted changes to tracked files (set when a collection starts; a
    #: conversion read from ``run.json`` has not been checked against one).
    checkout_dirty: bool = False
    #: The digest of the connector's key code the conversion ran with; empty
    #: for a conversion recorded without one, which is not compared on it.
    connector_digest: str = ""
    #: The digest of the card scripts converted (``converted_provenance.script_digest``).
    script_digest: str = ""
    #: The collection version of the connector JAR a collection checked; None
    #: for a tree's own conversion, and for a collecting invocation that
    #: recorded none (collected before the version existed).
    collection_version: int | None = None

    @property
    def run(self) -> Path:
        """The conversion's run directory."""
        return self.manifest.parent

    def recorded(self) -> dict[str, Any]:
        """The record a collector keeps in its own ``run.json``."""
        return {
            "run": self.run.as_posix(), "forge_commit": self.forge_commit,
            "forge_dirty": self.forge_dirty, "sidecar_digest": self.sidecar_digest,
            "checkout_dirty": self.checkout_dirty,
            "connector_digest": self.connector_digest,
            "script_digest": self.script_digest,
        }


def latest_conversion(document: Mapping[str, Any], manifest: Path) -> Conversion | None:
    """The conversion the latest invocation that changed the tree recorded,
    or None when no invocation of ``document`` records one.

    Raises :class:`ConversionRefused` when that invocation did not finish
    whole (its record is ``null``), names no full Forge commit, or names no
    script digest (a conversion made before it was recorded).
    """
    invocations = document.get("invocations")
    for entry in reversed(invocations if isinstance(invocations, list) else []):
        if isinstance(entry, dict) and CONVERSION_MEMBER in entry:
            return _with_scripts(_conversion(entry[CONVERSION_MEMBER], manifest))
    return None


def _with_scripts(conversion: Conversion) -> Conversion:
    if not conversion.script_digest:
        raise ConversionRefused(
            f"{conversion.manifest}: its conversion names no script digest, so it was "
            "converted before the digest was recorded; reconvert the tree with --replace"
        )
    return conversion


def _conversion(record: Any, manifest: Path) -> Conversion:
    if not isinstance(record, dict):
        raise ConversionRefused(
            f"{manifest}: the last convert into this tree did not finish whole, "
            "so the tree is no conversion a collection may join against; "
            "reconvert it with --replace"
        )
    commit = record.get("forge_commit")
    if not is_full_commit(commit):
        raise ConversionRefused(
            f"{manifest}: its conversion names no Forge commit ({commit!r}); "
            "reconvert the tree from a Forge checkout"
        )
    return Conversion(
        manifest=manifest, forge_commit=commit,
        forge_dirty=bool(record.get("forge_dirty")),
        sidecar_digest=str(record.get("sidecar_digest") or ""),
        connector_digest=str(record.get("connector_digest") or ""),
        script_digest=str(record.get("script_digest") or ""),
    )


def _manifest_attributes(manifest_text: str) -> dict[str, str]:
    """A JAR manifest's main attributes, its continuation lines joined."""
    attributes: dict[str, str] = {}
    name = None
    for line in manifest_text.splitlines():
        if line.startswith(" ") and name is not None:
            attributes[name] += line[1:]
        elif ":" in line:
            name, _, value = line.partition(":")
            attributes[name] = value.strip()
    return attributes


def manifest_forge_commit(manifest_text: str) -> str | None:
    """The full Forge commit a JAR manifest's :data:`MANIFEST_COMMIT_ATTRIBUTE`
    names, or None when it names none (a connector built before it was
    written, or a build that could not ask git)."""
    commit = _manifest_attributes(manifest_text).get(MANIFEST_COMMIT_ATTRIBUTE)
    return commit if is_full_commit(commit) else None


def manifest_collection_version(manifest_text: str) -> int | None:
    """The collection version a JAR manifest's :data:`MANIFEST_VERSION_ATTRIBUTE`
    names, or None when it names no positive integer (a connector built
    before the attribute was written)."""
    value = _manifest_attributes(manifest_text).get(MANIFEST_VERSION_ATTRIBUTE, "")
    return int(value) if _MANIFEST_VERSION.fullmatch(value) else None


def require_same_scripts(conversion: Conversion, found: str, forge: Path) -> None:
    """Refuse a collection whose workers would read other card scripts than
    ``conversion`` converted: ``found`` is the script digest of the Forge
    checkout ``forge`` the workers read them from."""
    if found != conversion.script_digest:
        # Both digests first: run.json's outcome keeps a message's first 300
        # characters, and the two paths can be long.
        raise ConversionRefused(
            f"scripts: conversion {conversion.script_digest}, checkout {found}: the workers "
            "would play other card scripts than the keys were converted from (checkout "
            f"{forge}, converted tree {conversion.run}). Reconvert the tree from this "
            "checkout, or check out the scripts the tree was converted from"
        )


def require_same_connector_code(conversion: Conversion, jar_digest: str, jar: Path) -> None:
    """Refuse a connector whose key code differs from the one that made
    ``conversion``'s sidecars; a conversion recorded without a digest passes."""
    if conversion.connector_digest and conversion.connector_digest != jar_digest:
        raise ConversionRefused(
            f"the converted tree was converted by connector key code "
            f"{conversion.connector_digest[:12]}, but the connector JAR {jar} has "
            f"{jar_digest[:12]}: the records' provenance keys would join against "
            "another conversion's lines. Reconvert the tree with this connector, or "
            "rebuild the connector from the conversion's sources"
        )


def require_checkout_at_jar_commit(
    checkout_commit: str | None, jar_commit: str, forge: Path, jar: Path,
) -> None:
    """Refuse a collection whose workers would read card scripts from a Forge
    checkout at another commit than the connector JAR was built at (or from
    a directory that is no checkout, so no commit names the scripts)."""
    if checkout_commit is None:
        raise ConversionRefused(
            f"the Forge directory {forge} is no git checkout, so the card scripts the "
            f"workers read name no commit (connector JAR {jar}, built at Forge {jar_commit}); "
            "point ../forge at a checkout at the connector's commit"
        )
    if checkout_commit != jar_commit:
        raise ConversionRefused(
            f"the Forge checkout is at {checkout_commit}, but the connector was "
            f"built at Forge {jar_commit}: the workers would play card scripts another "
            f"commit wrote than the engine the JAR links (checkout {forge}, "
            f"connector JAR {jar}). Check out the connector's commit, or reinstall "
            "Forge and rebuild the connector"
        )


def recorded_conversions(document: Mapping[str, Any], manifest: Path) -> list[Conversion]:
    """Every conversion the invocations of a collection's ``run.json`` record,
    in order, each with its invocation's collection version (each collecting
    command keeps the conversion it ran against as :data:`CONVERSION_MEMBER`,
    the version as :data:`COLLECTION_VERSION_MEMBER`); an invocation that
    recorded no conversion is passed over."""
    invocations = document.get("invocations")
    return [
        replace(
            _conversion(entry[CONVERSION_MEMBER], manifest),
            collection_version=collection_version(entry.get(COLLECTION_VERSION_MEMBER)),
        )
        for entry in (invocations if isinstance(invocations, list) else [])
        if isinstance(entry, dict) and isinstance(entry.get(CONVERSION_MEMBER), dict)
    ]


def _same_connector(recorded: Conversion, wanted: Conversion) -> bool:
    return not (recorded.connector_digest and wanted.connector_digest) or (
        recorded.connector_digest == wanted.connector_digest)


def _same_version(recorded: Conversion, wanted: Conversion) -> bool:
    return wanted.collection_version is None or (
        recorded.collection_version == wanted.collection_version)


def _same_records(recorded: Conversion, wanted: Conversion) -> bool:
    """Whether records collected against ``recorded`` are ``wanted``'s: the
    same sidecars, connector key code and collection version."""
    return (
        recorded.sidecar_digest == wanted.sidecar_digest
        and _same_connector(recorded, wanted)
        and _same_version(recorded, wanted)
    )


def require_same_conversion(recorded: Conversion, wanted: Conversion) -> None:
    """Refuse records collected against another conversion than ``wanted``'s:
    one that differs in sidecar digest keyed its records to other lines than
    ``wanted``'s tree holds. The connector digests are compared when both
    carry one, and the collection versions when ``wanted`` names one (a
    collection's does, a tree's own does not), a record naming none then
    differing. The Forge commits take no part."""
    if _same_records(recorded, wanted):
        return
    # Both sides first, and tersely: run.json's outcome keeps a message's
    # first 300 characters, and each side is about 100 of them.
    side = "tree" if wanted.collection_version is None else "collection"
    raise ConversionRefused(
        f"records: {_described(recorded)}; {side}: {_described(wanted)}: a records "
        f"directory holds one conversion at one collection version (records "
        f"{recorded.manifest}, converted tree {wanted.run}). Collect into a new "
        "directory, or reconvert the tree at the records' conversion"
    )


def _described(conversion: Conversion) -> str:
    """A conversion as a refusal names it, tersely: its sidecars, its
    connector key code and, when it names one, the collection version."""
    version = conversion.collection_version
    return (
        f"sidecars {conversion.sidecar_digest} connector "
        f"{conversion.connector_digest[:12] or '(none)'}"
        + ("" if version is None else f" version {version}")
    )


def require_one_version(conversions: Iterable[Conversion]) -> None:
    """Refuse records whose collecting invocations name more than one
    collection version, or of which one names none (collected before the
    version existed): the records a corpus is built from are of one version."""
    recorded = list(conversions)
    unversioned = next((c for c in recorded if c.collection_version is None), None)
    if unversioned is not None:
        raise ConversionRefused(
            f"records {unversioned.manifest}: an invocation names no collection_version, "
            "so it was collected before the collection version existed; recollect it"
        )
    versions = sorted({c.collection_version for c in recorded})
    if len(versions) > 1:
        manifests = ", ".join(sorted({str(c.manifest) for c in recorded}))
        raise ConversionRefused(
            f"records: collection versions {', '.join(map(str, versions))}: a corpus is "
            f"built from records of one collection version ({manifests}). Name a records "
            "directory holding one"
        )
