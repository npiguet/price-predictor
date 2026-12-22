"""The effect-record collection flags every collecting supervisor carries:
``sealed match-outcomes`` and the two ``effects`` collectors, so the three
cannot drift into collecting under different defaults.

Hides the flags themselves (names, types, help, which directed-fork flags a
command takes), how parsed flags become one ``CollectionCaps`` and which
combinations are refused, the ``--directed-fork-probabilities`` file format,
and how a rule to fork for is checked against the rules catalogue and the
connector before any game. The caps' values, names and defaults are defined
once, in ``sealed.domain.collection_settings``. Loads no torch: the ``effects``
parser imports it.
"""

from sealed.infrastructure.collection_flags._caps import collection_caps, directed_fork_needs
from sealed.infrastructure.collection_flags._flags import add_collection_flags

__all__ = [
    "add_collection_flags",
    "collection_caps",
    "directed_fork_needs",
]
