"""Each card's winnability labels: how much a card's presence in a deck, on the
battlefield or in a color goes with winning, counted from the cards-played corpus.

Hides the counters, the shrinkage, the per-label weights, the stratified
training/validation split and the winnability-label file's cells, which
``load_labels`` reads back.
"""

from sealed.application.winnability_labels._label_file import (
    COUNTER_COLUMNS,
    LABEL_NAMES,
    load_labels,
    require_label_columns,
    require_label_file,
)
from sealed.application.winnability_labels._split import split_cards
from sealed.application.winnability_labels._table import WinnabilityLabelTable

__all__ = [
    "COUNTER_COLUMNS",
    "LABEL_NAMES",
    "WinnabilityLabelTable",
    "load_labels",
    "require_label_columns",
    "require_label_file",
    "split_cards",
]
