"""A command's Forge workers: started, restarted, recycled and stopped, and their logs read.

Hides which workers run and why each ended, how a worker is asked to stop at its
game's end, where a start's own lines begin in a slot's log, the JSON of the
status line a worker prints, and the pattern of each kind of failure line.
"""

from forge_runner.worker_pool._failure_lines import WorkerFailure, WorkerFailures
from forge_runner.worker_pool._log_files import WorkerLogFiles
from forge_runner.worker_pool._log_report import WorkerLogReport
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
    render_fork_refusals,
    render_hook_failures,
)
from forge_runner.worker_pool._stops import (
    DEFAULT_RECYCLE_SECONDS,
    DEFAULT_STOP_TIMEOUT,
    RECYCLE_SECONDS_HELP,
    RECYCLE_SECONDS_PROPERTY,
    STOP_FILE_PROPERTY,
    STOP_TIMEOUT_HELP,
    WorkerStops,
    WorkerStopSettings,
    add_worker_stop_flags,
    graceful_popen_options,
    recycle_seconds,
    stop_timeout,
)

__all__ = [
    "ALLOW_DEGRADED_HELP",
    "DEFAULT_RECYCLE_SECONDS",
    "DEFAULT_STOP_TIMEOUT",
    "MAX_WORKERS",
    "RECYCLE_SECONDS_HELP",
    "RECYCLE_SECONDS_PROPERTY",
    "STOP_FILE_PROPERTY",
    "STOP_TIMEOUT_HELP",
    "ForgeWorkerPool",
    "PoolOptions",
    "WorkerEngineRefused",
    "WorkerFailure",
    "WorkerFailures",
    "WorkerLogFiles",
    "WorkerLogReport",
    "WorkerStartError",
    "WorkerStopSettings",
    "WorkerStops",
    "add_worker_stop_flags",
    "graceful_popen_options",
    "recycle_seconds",
    "render_fork_refusals",
    "render_hook_failures",
    "stop_timeout",
    "worker_count",
]
