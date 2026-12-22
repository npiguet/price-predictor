"""The caps a collection run applies, as the ``effects`` package reads them.

Defined once in ``sealed.domain.collection_caps``, which ``sealed`` may import
and this package may too; this module is the name ``effects`` code imports
them by.
"""

from sealed.domain.collection_caps import (
    DIRECTED_RULE_PROBABILITY_PREFIX,
    CollectionCaps,
)

__all__ = [
    "DIRECTED_RULE_PROBABILITY_PREFIX",
    "CollectionCaps",
]
