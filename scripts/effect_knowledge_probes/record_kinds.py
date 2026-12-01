"""Which records a probe reads: a resolution's effect half, with its acting ability.

The probes read decoded records (``effects.domain.records.EffectRecord``); the
shard scanners of ``scripts/_lib/raw_records.py`` read the same test off raw
dicts, a fork's half included as here.

Nothing here does work at import time.
"""

from __future__ import annotations


def is_effect_half(record) -> bool:
    """A resolution record at its resolution moment, a fork's included."""
    from effects.domain.records import Moment, RecordKind

    return record.kind is RecordKind.RESOLUTION and record.moment is Moment.RESOLUTION


def is_acting_effect_half(record) -> bool:
    """An effect half that names the ability it resolves."""
    return is_effect_half(record) and bool(record.ability)
