"""What the sealed pipeline does, one entry per command or shared concept.

A command's code is in the entry named like the command; what several commands
share is named for the concept. Each entry says what it hides in its docstring
and lists its interface in ``__all__``. Import a name from the entry, never from
a module inside it: ``tests/unit/sealed/test_application_boundaries.py`` holds
each interface and the entries that load no torch.

- ``deck_building``: a builder (deck search or deck picker) turns pools into
  decks; scoring and listing decks (``build-decks``, ``pick-decks``).
- ``winnability_labels``: each card's winnability labels, counted from the
  cards-played corpus.
- ``train_encoder``: trains the sealed encoder on winnability labels.
- ``train_scorer``: trains the deck scorer on the match-outcomes corpus,
  Phase A and Phase B.
- ``train_picker``: trains the deck picker against the training scorer.
- ``match_outcomes``: plays matches on a worker pool and appends the
  match-outcomes and cards-played corpora.
- ``playtest_scorer``: scorer decks against the forge-best decks of fresh pools.
- ``encode_cards``: writes the card embedding of every converted card.
- ``build_vocab``: writes the sealed vocabulary.
- ``analyze_generated_decks``: composition statistics of generated decks.

``generate-pools`` has no entry: its command calls the connector directly.

This module imports none of them, so importing one entry never loads another.
"""
