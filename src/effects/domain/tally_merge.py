"""Adding one tally into another, field by field, by what each field holds.

One function rather than a hand-written ``merge`` per tally class, so a new
field cannot be forgotten in one.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import fields, is_dataclass

#: Field metadata naming a field that identifies one part rather than counting
#: anything in it, such as a shard's name: :func:`merge_into` leaves it alone.
NOT_MERGED = {"merge": False}


def _union(mine: set, theirs) -> None:
    mine |= theirs


def _union_set_values(mine: dict, theirs: dict) -> None:
    for key, values in theirs.items():
        mine.setdefault(key, set()).update(values)


#: The containers merged in place, in the order they are tried: a ``Counter``
#: is a dict too, so it comes first.
_IN_PLACE = (
    (Counter, Counter.update),
    (set, _union),
    (list, list.extend),
    (dict, _union_set_values),
)


def merge_into(target, other) -> None:
    """Add every field of the dataclass ``other`` into ``target``'s.

    A ``Counter`` adds, a set unions, a list extends, a dict unions its set
    values key by key, an ``int`` sums, an object with its own ``merge`` merges through it, and a
    nested dataclass recurses. Anything else raises ``TypeError`` rather than
    keeping one side's value.
    """
    for spec in fields(target):
        if spec.metadata.get("merge", True):
            _merge_field(target, other, spec.name)


def _merge_field(target, other, name: str) -> None:
    mine, theirs = getattr(target, name), getattr(other, name)
    in_place = next(
        (merge for kind, merge in _IN_PLACE if isinstance(mine, kind)), None
    )
    if in_place is not None:
        in_place(mine, theirs)
    elif isinstance(mine, int):
        setattr(target, name, mine + theirs)
    elif hasattr(mine, "merge"):
        mine.merge(theirs)
    elif is_dataclass(mine):
        merge_into(mine, theirs)
    else:
        raise TypeError(
            f"{type(target).__name__}.{name}: cannot merge a "
            f"{type(mine).__name__}"
        )
