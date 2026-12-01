"""Concepts the scripts under ``scripts/`` share: the card they all read.

``_lib`` holds generic helpers (statistics, file writers); this package holds
the domain, read the same way by every probe family. A script reaches it as it
reaches ``_lib``, with the ``scripts`` directory on its path::

    from _domain.card import Card

Production code never imports from here; ``src`` stays the only library.
"""
