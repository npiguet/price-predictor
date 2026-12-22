"""Infrastructure: load and save MtgTokenizer vocabulary files."""

from __future__ import annotations

from pathlib import Path

from cards.domain.tokenizer import MtgTokenizer

__all__ = ["load_tokenizer", "save_vocabulary", "vocabulary_of"]


def save_vocabulary(vocab: dict[str, int], path: Path) -> None:
    """Write vocab.txt: one token per line, line number = token ID.

    Tokens are sorted by their ID value before writing. The file is
    UTF-8 encoded with no trailing whitespace or blank lines.
    """
    tokens_by_id = sorted(vocab.items(), key=lambda x: x[1])
    lines = [token for token, _ in tokens_by_id]
    path.write_text("\n".join(lines), encoding="utf-8")


def _require_token(lines: list[str], index: int, token: str, absent: str) -> None:
    """Raise unless ``lines[index]`` is ``token``; ``absent`` names a missing line."""
    if len(lines) <= index or lines[index] != token:
        got = lines[index] if len(lines) > index else absent
        raise ValueError(
            f"vocab.txt must have '{token}' at line {index}, got: {got!r}"
        )


def vocabulary_of(lines: list[str]) -> dict[str, int]:
    """``{token: id}`` of a vocabulary's token lines, ``[PAD]`` and ``[UNK]``
    checked at lines 0 and 1: what :func:`load_tokenizer` reads, for a reader
    whose file holds more than the tokens."""
    _require_token(lines, 0, MtgTokenizer.PAD, "empty file")
    _require_token(lines, 1, MtgTokenizer.UNK, "missing")

    return {token: i for i, token in enumerate(lines)}


def load_tokenizer(vocab_path: Path) -> MtgTokenizer:
    """Load an MtgTokenizer from a vocab.txt file: FileNotFoundError without
    one, ValueError unless ``[PAD]`` is at line 0 and ``[UNK]`` at line 1."""
    if not vocab_path.exists():
        raise FileNotFoundError(f"Vocabulary file not found: {vocab_path}")
    return MtgTokenizer(vocabulary_of(vocab_path.read_text(encoding="utf-8").splitlines()))
