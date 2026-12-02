"""The keyword vocabulary of the per-card feature table.

``p0b_card_table.py`` writes one ``kw_*`` flag per keyword here; the
counterfactual battery (``c_common.KEYWORD_FLAGS``) reads the flags of the
keywords it substitutes from the same table, so both name them through
:data:`KW_COL`.
"""

from __future__ import annotations

import re

KEYWORDS = [
    "flying", "lifelink", "vigilance", "first strike", "double strike",
    "deathtouch", "trample", "haste", "reach", "defender", "menace",
    "hexproof", "indestructible", "ward", "protection from", "flash",
    "shroud", "prowess", "fear", "intimidate", "shadow", "skulk",
    "horsemanship", "can't be blocked",
]
KW_COL = {k: "kw_" + re.sub(r"[^a-z]+", "_", k).strip("_") for k in KEYWORDS}
