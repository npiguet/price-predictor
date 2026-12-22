"""A command's Forge workers: started, restarted, recycled and stopped, and their logs read.

Hides which workers run and why each ended, how a worker is asked to stop at its
game's end, where a start's own lines begin in a slot's log, the JSON of the
status line a worker prints, and the pattern of each kind of failure line.
"""

from forge_runner.worker_pool._failure_lines import WorkerFailure, WorkerFailures
from forge_runner.worker_pool._pool import (
    MAX_WORKERS,
    ForgeWorkerPool,
    PoolOptions,
    WorkerStartError,
    worker_count,
)
from forge_runner.worker_pool._status_line import (
    ALLOW_DEGRADED_HELP,
    WorkerEngineRefused,
)
from forge_runner.worker_pool._stops import (
    WorkerStops,
    WorkerStopSettings,
    add_worker_stop_flags,
    graceful_popen_options,
    recycle_seconds_field,
    stop_timeout_field,
)
from forge_runner.worker_pool._worker_logs import WorkerLogs

__all__ = [
    "ALLOW_DEGRADED_HELP",
    "MAX_WORKERS",
    "ForgeWorkerPool",
    "PoolOptions",
    "WorkerEngineRefused",
    "WorkerFailure",
    "WorkerFailures",
    "WorkerLogs",
    "WorkerStartError",
    "WorkerStopSettings",
    "WorkerStops",
    "add_worker_stop_flags",
    "graceful_popen_options",
    "recycle_seconds_field",
    "stop_timeout_field",
    "worker_count",
]
