"""Each card's winnability labels: how much a card's presence in a deck, on the
battlefield or in a color goes with winning, counted from the cards-played corpus.

Hides the counters, the shrinkage, the per-label weights, the stratified
training/validation split and the columns of the winnability-label file.
"""

from sealed.application.winnability_labels._labels import LABEL_NAMES
from sealed.application.winnability_labels._split import split_cards
from sealed.application.winnability_labels._table import WinnabilityLabelTable

__all__ = ["LABEL_NAMES", "WinnabilityLabelTable", "split_cards"]
