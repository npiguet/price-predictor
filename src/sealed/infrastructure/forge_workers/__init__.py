"""Sealed's Forge worker JVMs: the match worker, the pool and playtest workers.

Hides how each is launched (main class, classpath, heap, process group), the
``-D`` properties and arguments a launch becomes and their order, how a
playtest worker is watched and restarted, and the dropped-event files the match
workers leave beside their shards. Callers describe a match worker's launch
with ``WorkerLaunch`` and its three parts.
"""

from sealed.infrastructure.forge_workers._dropped_events import dropped_events_report
from sealed.infrastructure.forge_workers._launch import (
    WorkerDecks,
    WorkerLaunch,
    WorkerRecords,
    WorkerStopProtocol,
)
from sealed.infrastructure.forge_workers._match_worker import MatchWorkerConnector
from sealed.infrastructure.forge_workers._playtest import PlaytestConnector

__all__ = [
    "MatchWorkerConnector",
    "PlaytestConnector",
    "WorkerDecks",
    "WorkerLaunch",
    "WorkerRecords",
    "WorkerStopProtocol",
    "dropped_events_report",
]
