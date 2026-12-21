"""The converted cards of one tree, by card name: their text, their parsed
card and their embedding.

Centralises the sanitization, prefix-fallback lookup and filename corrections
that turn a card name into a file. Both ``.txt`` (converted cards) and ``.npz``
(card embeddings) live in the same letter-keyed directory layout, so one
lookup serves both.

The ``.npz`` embeddings may live in a tree of their own (``card_embeddings_path``,
``encode-cards --card-embeddings-path``), laid out like the cards tree; without
one they sit beside the cards.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from price_predictor.domain.card_text import ConvertedCardText
from price_predictor.domain.entities import Card
from price_predictor.infrastructure.card_filenames import sanitize_card_name
from price_predictor.infrastructure.converted_card_parser import parse_converted_file
from sealed.infrastructure.card_files._embeddings import (
    EmbeddingSlot,
    delete_embeddings,
    embedding_slots,
    first_embedding_width,
    read_embedding,
)
from sealed.infrastructure.card_files._names import split_filename

_TEXT = ".txt"
_EMBEDDING = ".npz"


class ConvertedCards:
    """The converted cards of one ``cardsfolder`` tree and their embeddings,
    asked by card name.

    Card names from match outcomes / pool files use the canonical Forge
    spelling (e.g. ``"Lim-Dûl's Vault"``); on-disk filenames are ASCII,
    lowercase, punctuation-stripped (``"lim_duls_vault.npz"``). Double-faced,
    split, and adventure cards have filenames like ``"frontface_backface.npz"``
    but the source files reference only the front face — those are resolved
    by prefix search.

    ``card_embeddings_path`` is the root of the ``.npz`` tree, laid out like
    ``cards_path``; None means ``cards_path``.
    """

    def __init__(
        self, cards_path: Path, *, card_embeddings_path: Path | None = None,
    ) -> None:
        self._cards_path = cards_path
        self._card_embeddings_path = (
            cards_path if card_embeddings_path is None else card_embeddings_path
        )
        #: Per root, each directory's entries by filename.
        self._letter_index: dict[Path, dict[str, dict[str, Path]]] = {}
        self._loaded_rows: dict[str, np.ndarray | None] = {}
        self._text_cache: dict[str, ConvertedCardText | None] = {}

    @property
    def cards_dir(self) -> Path:
        """The root of the converted cards, for a message naming it."""
        return self._cards_path

    @property
    def embeddings_dir(self) -> Path:
        """The root of the ``.npz`` tree, for a message naming it: the cards'
        own unless the embeddings were given a tree apart."""
        return self._card_embeddings_path

    def __contains__(self, card_name: str) -> bool:
        """Whether the tree holds a converted card of that name."""
        return self._text_path(card_name) is not None

    def stem(self, card_name: str) -> str | None:
        """The name, without extension, of the card's files in the tree (its
        text and its embedding share it), or None for a card the tree lacks:
        what a listing of the tree's files is matched to a card name by."""
        path = self._text_path(card_name)
        return None if path is None else path.stem

    def text(self, card_name: str) -> ConvertedCardText | None:
        """The card's converted text, or None for a card the tree lacks.

        Memoized by name, so repeated lookups — e.g. ``compute_basic_lands``
        re-reading the chosen cards' mana costs on every deck in ``pick-decks``
        / ``build-decks`` — become a dict hit instead of re-opening the
        ``.txt``. ``ConvertedCardText`` is treated read-only by all callers, so
        the cached instance is shared directly (no copy needed).
        """
        if card_name not in self._text_cache:
            path = self._text_path(card_name)
            self._text_cache[card_name] = (
                ConvertedCardText.from_file(path) if path else None
            )
        return self._text_cache[card_name]

    def card(self, card_name: str) -> Card | None:
        """The card parsed from its converted text, or None for a card the
        tree lacks or whose text does not parse (logged as a warning)."""
        path = self._text_path(card_name)
        return parse_converted_file(path) if path else None

    def embedding(self, card_name: str) -> np.ndarray | None:
        """The card's stored embedding, or None for a card without one.

        Memoized by name: cards recur heavily across sealed pools, so the
        cache turns repeated lookups into a dict hit instead of re-opening and
        decompressing the ``.npz`` every time (the dominant cost in
        ``pick-decks`` / ``build-decks`` / ``playtest-scorer``, which reload
        per pool). A copy is returned on each call, so a caller cannot change
        the cached row.
        """
        if card_name not in self._loaded_rows:
            path = self._embedding_path(card_name)
            if path is None:
                self._loaded_rows[card_name] = None
            else:
                self._loaded_rows[card_name] = read_embedding(path)
        cached = self._loaded_rows[card_name]
        return None if cached is None else cached.copy()

    def expected_embedding_path(self, card_name: str) -> Path:
        """Where the card's embedding is looked for first, for a message
        naming a missing one."""
        filename, subdirectory = split_filename(card_name)
        return self._card_embeddings_path / subdirectory / f"{filename}{_EMBEDDING}"

    def embedding_width(self) -> int | None:
        """The width of the stored embeddings, read from the first one found;
        None for a tree that holds none. For a check made before any card is
        asked for."""
        return first_embedding_width(self._card_embeddings_path)

    def embedding_slots(self) -> Iterator[EmbeddingSlot]:
        """Every converted card of the tree, in sorted file order, with the
        place of its embedding (``encode-cards`` fills the empty ones)."""
        return embedding_slots(self._cards_path, self._card_embeddings_path)

    def clear_embeddings(self) -> None:
        """Delete every ``.npz`` of the embeddings tree (``encode-cards --clean``)."""
        delete_embeddings(self._card_embeddings_path)

    def _text_path(self, card_name: str) -> Path | None:
        return self._find_file(card_name, _TEXT)

    def _embedding_path(self, card_name: str) -> Path | None:
        return self._find_file(card_name, _EMBEDDING)

    def _root_for(self, ext: str) -> Path:
        """The tree a file of this extension is looked up in."""
        return self._card_embeddings_path if ext == _EMBEDDING else self._cards_path

    def _find_file(self, card_name: str, ext: str) -> Path | None:
        hit = self._find_exact_or_prefix(card_name, ext)
        if hit is not None:
            return hit
        # ``Front // Back`` fallback: Forge writes meld cards under the
        # front-face name only ("Bruna, the Fading Light // Brisela, Voice
        # of Nightmares" -> ``bruna_the_fading_light.txt``), and some
        # double-faced filenames carry typos ("...minsdstinger") that the
        # front-face prefix search still resolves. Retry with the front face.
        if " // " in card_name:
            front_face = card_name.split(" // ", 1)[0].strip()
            if front_face:
                return self._find_exact_or_prefix(front_face, ext)
        return None

    def _find_exact_or_prefix(self, card_name: str, ext: str) -> Path | None:
        filename, subdirectory = split_filename(card_name)
        root = self._root_for(ext)
        index = self._index_for(root, subdirectory)

        exact = index.get(f"{filename}{ext}")
        if exact is not None:
            return exact

        prefix = filename + "_"
        for fname, path in index.items():
            if fname.endswith(ext) and fname.startswith(prefix):
                if self._prefix_hit_agrees(self._card_text_of(root, path), filename):
                    return path
        return None

    def _card_text_of(self, root: Path, path: Path) -> Path:
        """The card's ``.txt`` for a file found under ``root``: beside it in
        the cards tree, at the same place in it for an embedding apart."""
        if root == self._cards_path:
            return path if path.suffix == _TEXT else path.with_suffix(_TEXT)
        return (self._cards_path / path.relative_to(root)).with_suffix(_TEXT)

    def _prefix_hit_agrees(self, txt: Path, filename: str) -> bool:
        """Trust a prefix hit only when the file's own ``name:`` line does not
        contradict the queried name. Multi-face files carry the front-face
        name ("name: fire" in ``fire_ice.txt``), so front-face fallbacks pass;
        a single-face file whose name merely extends the query ("Undercity" →
        ``undercity_dire_rat.txt``) is rejected. Files without a readable
        ``name:`` line are trusted as before.
        """
        try:
            with open(txt, encoding="utf-8") as f:
                for _ in range(4):
                    line = f.readline()
                    if not line:
                        break
                    if line.startswith("name:"):
                        return sanitize_card_name(line[5:].strip()) == filename
        except OSError:
            pass
        return True

    def _index_for(self, root: Path, subdirectory: str) -> dict[str, Path]:
        """Index one directory of the tree at ``root`` by filename, memoized.

        ``subdirectory`` is the card's letter, or ``rebalanced``.
        """
        indexes = self._letter_index.setdefault(root, {})
        cached = indexes.get(subdirectory)
        if cached is not None:
            return cached
        directory = root / subdirectory
        index: dict[str, Path] = {}
        if directory.is_dir():
            for entry in directory.iterdir():
                index[entry.name] = entry
        indexes[subdirectory] = index
        return index
