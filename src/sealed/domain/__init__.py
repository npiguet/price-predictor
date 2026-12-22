"""The sealed pipeline's concepts, with no file, flag or JVM in them.

Each entry says what it hides in its docstring and lists its interface in
``__all__``. Import a name from the entry, never from a module inside it:
``tests/unit/sealed/test_domain_boundaries.py`` holds each interface and the
entries that load no torch.

- ``card_embedding_layout``: what each slot of a card embedding holds, read by
  the encoder, the scorer, the picker, the search and the probe scripts.
- ``card_encoder``: turns a converted card into its card embedding: the sealed
  encoder model and the deterministic features.
- ``deck``: a sealed pool, a deck built from it, and the basic lands that
  complete it.
- ``deck_scorer``: the deck scorer, the model that gives a deck its deck score.
- ``deck_search``: builds a deck by search with the deck scorer.
- ``deck_picker``: the deck picker, the model that ranks a pool's cards, and the
  pick walk that reads a deck off it.
- ``match``: what a match leaves behind: its outcome, its cards-played rows, a
  scorer playtest's win rates.
- ``collection_settings``: what a collection run asks of its workers: the
  effect-record caps and the directed-fork needs.

This module imports none of them, so importing one entry never loads another.
"""
