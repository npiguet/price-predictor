"""The converted source trees one run reads its ability texts from.

:class:`SourceTrees` is the value every command and worker names them by:
``--cards-folder`` plus the optional ``--altered-card-scripts`` tree.
:class:`ConvertedTrees` is what is read from them. ``build-corpus``'s split
and ``holdout-cards``' depletion list both come from
:meth:`ConvertedTrees.holdout`, one reading of the trees.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from effects.domain.provenance import SourceTree
from effects.infrastructure.card_sources import (
    ConvertedCard,
    load_card_texts,
    load_converted_cards,
)
from effects.infrastructure.sidecar_io import SidecarCache, load_tree_texts, sidecar_roots
from price_predictor.infrastructure.converted_provenance import (
    collection_conversion,
    sidecar_digest,
)

if TYPE_CHECKING:
    from effects.domain.split import HeldOutCards, HoldoutRule
    from price_predictor.domain.converted_provenance import Conversion


@dataclass(frozen=True, slots=True)
class SourceTrees:
    """``--cards-folder`` values plus the optional ``--altered-card-scripts`` tree.

    A plain value, so it pickles into a worker; every sidecar cache, folder
    list and root map a command reads its texts through is derived from it.
    """

    cards_folders: tuple[Path, ...]
    altered_card_scripts: Path | None = None

    @classmethod
    def of(
        cls, cards_folders: Iterable[Path | str],
        altered_card_scripts: Path | str | None = None,
    ) -> SourceTrees:
        return cls(
            tuple(Path(folder) for folder in cards_folders),
            Path(altered_card_scripts) if altered_card_scripts else None,
        )

    def folders(self) -> list[Path]:
        """Every tree's folder, the altered-card tree last where one is named."""
        folders = list(self.cards_folders)
        if self.altered_card_scripts is not None:
            folders.append(self.altered_card_scripts)
        return folders

    def sidecar_roots(self) -> dict[str, Path]:
        """``tree -> folder``, each card folder keyed by the tree its name ends
        in (FR-063b), so ``output/old-cardsfolder`` serves ``cardsfolder/`` keys."""
        return sidecar_roots(self.cards_folders, self.altered_card_scripts)

    def sidecar_cache(self) -> SidecarCache:
        """A fresh cache over these trees, for a caller that owns its tallies."""
        return SidecarCache(self.sidecar_roots())

    def converted_sidecar_digest(self) -> str:
        """The sidecar digest of the converted trees alone (``--cards-folder``),
        as ``convert`` records it: ``build-corpus``'s manifest records it, the
        ability cache's stamp too, and the trainer and the evaluator compare
        it. The altered-card tree is left out: collections extend it, and an altered card
        added since moves no key a corpus joined."""
        return sidecar_digest(sidecar_roots(self.cards_folders, None))

    def require_sidecar_digest(self, recorded: str, *, corpus: Path | str) -> None:
        """Refuse converted trees whose sidecars are not the ones ``corpus``'s
        manifest recorded: a reconverted tree joins the
        records' keys to other lines without anything raising."""
        found = self.converted_sidecar_digest()
        if found != recorded:
            # Both digests first: run.json's outcome keeps 300 characters.
            raise SidecarsChangedError(
                f"sidecars: corpus {recorded or '(none)'}, trees {found}: the converted "
                f"trees {', '.join(map(str, self.cards_folders))} are not the ones the "
                f"corpus {corpus} was built against (reconverted since, or another "
                "tree). Name the trees the corpus read with --cards-folder, or "
                "rebuild the corpus"
            )

    def conversion(self, *, jar: Path | None = None) -> Conversion:
        """The one conversion the card trees come from, read from its
        ``run.json`` and checked against the connector JAR (by default the
        workers') and the scripts the workers read, with the JAR's
        collection version: :class:`ConversionRefused` when a tree names
        none, the trees name two, or the scripts are not the ones converted
        (``collection_conversion``). The altered-card tree is the collector's
        own, never converted."""
        return collection_conversion(self.cards_folders, jar=jar)

    def converted(self, *, sidecars: SidecarCache | None = None) -> ConvertedTrees:
        """What is read from these trees; ``sidecars`` shares a cache already
        built over the same roots."""
        return ConvertedTrees(self.sidecar_roots(), sidecars)


class SidecarsChangedError(RuntimeError):
    """Converted trees whose sidecar digest is not the corpus manifest's."""


def process_sidecars(roots: Mapping[str, Path]) -> SidecarCache:
    """This process's sidecar cache over ``roots``, built once and kept.

    For worker processes, which receive the roots (:meth:`SourceTrees.sidecar_roots`)
    rather than a cache, which does not pickle, and read largely the same
    cards shard after shard. One cache per process: a different ``roots``
    replaces it.
    """
    return _process_sidecars(tuple(sorted(
        (str(tree), Path(folder)) for tree, folder in roots.items()
    )))


@lru_cache(maxsize=1)
def _process_sidecars(roots: tuple[tuple[str, Path], ...]) -> SidecarCache:
    return SidecarCache(dict(roots))


@dataclass(frozen=True)
class ConvertedTrees:
    """``tree -> folder`` over the converted trees (the altered-card tree included
    when named), and what is read from them, lazily and once; built by
    :meth:`SourceTrees.converted`."""

    roots: Mapping[str, Path]
    #: Built over ``roots`` when not given.
    sidecars: SidecarCache = field(default=None, compare=False, repr=False)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.sidecars is None:
            object.__setattr__(self, "sidecars", SidecarCache(self.roots))

    @property
    def cards_folder(self) -> Path | None:
        """The converted card tree, or None when no folder holds one."""
        return self.roots.get(SourceTree.CARDSFOLDER)

    @cached_property
    def converted_cards(self) -> dict[str, ConvertedCard]:
        """``card name -> its converted file``; empty without a card tree on disk."""
        folder = self.cards_folder
        if folder is None or not folder.is_dir():
            return {}
        return load_converted_cards(folder)

    @cached_property
    def card_files(self) -> dict[str, str]:
        """``card name -> tree-prefixed script file`` over the card tree."""
        return {name: card.script_file for name, card in self.converted_cards.items()}

    def card_texts(self) -> dict[str, list[str]]:
        """``card name -> the script texts of its sidecar's lines``."""
        return load_card_texts(self.card_files, self.sidecars)

    def token_texts(self) -> dict[str, list[str]]:
        """``token script file -> its sidecar's script texts``; empty without tokens."""
        return load_tree_texts(self.roots.get(SourceTree.TOKENSCRIPTS))

    def holdout(self, rule: HoldoutRule) -> HeldOutCards:
        """``rule`` applied over the card tree, token scripts as carriers."""
        from effects.domain.split import text_keyed_holdout

        return text_keyed_holdout(
            self.card_files, self.card_texts(), rule, token_texts=self.token_texts(),
        )
