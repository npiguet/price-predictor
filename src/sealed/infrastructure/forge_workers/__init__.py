"""Sealed's Forge worker JVMs: the match worker, the pool and playtest workers.

Hides how each is launched (main class, classpath, heap, process group), the
``-D`` properties and arguments a launch becomes and their order, how a
playtest worker is watched and restarted, the files a playtest's round robin is
laid out in and read back from, and the dropped-event files the match workers
leave beside their shards. Callers describe a match worker with
``WorkerLaunch`` and start it with its ``start``.
"""

from sealed.infrastructure.forge_workers._dropped_events import dropped_events_report
from sealed.infrastructure.forge_workers._launch import WorkerDecks, WorkerLaunch
from sealed.infrastructure.forge_workers._playtest import PlaytestConnector

__all__ = [
    "PlaytestConnector",
    "WorkerDecks",
    "WorkerLaunch",
    "dropped_events_report",
]
