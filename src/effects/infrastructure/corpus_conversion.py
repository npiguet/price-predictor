"""``build-corpus`` joins its shards only against the conversion they were
collected against: the records directory's recorded
conversions (``forge_runner.conversion_record``) must be
the card trees' own."""

from __future__ import annotations

from pathlib import Path

from effects.infrastructure.shard_io import iter_shards
from forge_runner.conversion_record import require_joinable, trees_conversion


def require_collected_against(records_dir: Path, cards_folders: tuple[Path, ...]) -> None:
    """Refuse (``ConversionRefused``) a records directory whose shards name no
    conversion or one differing from ``cards_folders``'; a directory holding
    no shard is left to ``build-corpus``'s own refusal."""
    shards = iter_shards(records_dir)
    if shards:
        require_joinable(records_dir, shards, trees_conversion(cards_folders))
