"""The sealed pipeline's adapters, one package per piece of knowledge.

Each package says what it hides in its docstring and lists its interface in
``__all__``. Import a name from the package, never from a module inside it:
``tests/unit/sealed/test_infrastructure_boundaries.py`` holds each interface,
the directions the packages import each other in, and the packages that load
no torch.

- ``card_files``: where a converted card's script and its embedding are on disk.
- ``corpus_files``: the line grammars of the pools, generated-decks,
  match-outcomes and cards-played files.
- ``checkpoints``: the ``.pt`` files of the sealed encoder, the deck scorer and
  the deck picker.
- ``scorer_training_examples``: a match outcome as tensors the scorer trains on.
- ``forge_workers``: the match, pool and playtest worker JVMs.
- ``collection_flags``: the effect-record collection flags ``match-outcomes``
  shares with the ``effects`` collectors.
- ``trainer_resume``: the value a resumable trainer flag takes, and what a trainer
  records of its config for a resumed run to read back.
- ``command_line``: ``python -m sealed``, the composition root.

This module imports none of them, so importing one package never loads another.
"""
