"""Worker status lines as ``WorkerStatus`` prints them, for the tests that feed
a supervisor or a log scan worker logs.

``stand_in_worker.py`` runs as a child process on this module, so it imports
nothing of ours: the child needs no ``PYTHONPATH`` and starts in less time."""

from __future__ import annotations

import json

#: ``WorkerStatus.LINE``, which ``test_worker_status.py`` holds this to.
STATUS_PREFIX = "Effect records: status: "

#: ``PinnedForgePreferences.PINNED`` as the line spells it.
PINNED_PREFERENCES = {
    "mulligan_rule": "London", "filtered_hands": False, "performance_mode": False,
    "ui_language": "en-US", "load_nonlegal_cards": True, "load_unknown_cards": True,
}


#: The Forge commit a whole worker's builds name: its engine's and its connector's.
FORGE_COMMIT = "0123456789abcdef0123456789abcdef01234567"
#: The collection version a whole worker's connector names.
COLLECTION_VERSION = 1


def hooks_document(mode: str = "patched", gaps: tuple[str, ...] = (), **builds: object) -> dict:
    """A status line's ``hooks``: ``mode``, ``gaps``, both builds at
    :data:`FORGE_COMMIT` from a clean checkout and the connector at
    :data:`COLLECTION_VERSION`, ``builds`` replacing them."""
    return {
        "mode": mode, "gaps": list(gaps), "forge_build_commit": FORGE_COMMIT,
        "forge_build_dirty": False, "connector_forge_commit": FORGE_COMMIT,
        "collection_version": COLLECTION_VERSION, **builds,
    }


def status_document(lifetime: str) -> dict:
    """A patched, whole worker's status object with every count empty."""
    return {
        "lifetime": lifetime,
        "hooks": hooks_document(),
        "pinned_preferences": dict(PINNED_PREFERENCES),
        "hook_failures": {"connector": {}, "forge": {}},
        "fork_refusals": {},
        "directed": {},
    }


def status_line(lifetime: str = "a", **members: object) -> str:
    """The status line of ``lifetime``, ``members`` replacing the document's
    own: ASCII, compact, one line, as the Java side writes it."""
    document = status_document(lifetime)
    document.update(members)
    return STATUS_PREFIX + json.dumps(document, separators=(",", ":"))


def directed_counts(**given: int) -> dict[str, int]:
    """A directed rule's six counts in the tally's order, those not given at 0."""
    names = ("matched", "drawn", "budget_blocked", "taken", "kept", "precondition_threw")
    return {name: given.get(name, 0) for name in names}
