"""MatchWorkerConnector: launches a Java MatchWorkerMain subprocess, as a
:class:`WorkerLaunch` describes it."""

from __future__ import annotations

import subprocess
from typing import IO

from price_predictor.infrastructure import forge_classpath, jvm_processes
from price_predictor.infrastructure.worker_stops import graceful_popen_options
from sealed.infrastructure.forge_workers._launch import WorkerLaunch
from sealed.infrastructure.forge_workers._properties import system_properties

#: The worker's ``-Xmx``. 1200m is containment, not a memory budget. Forge
#: misbehaves late in a JVM's life — runaway allocation, loops that do not
#: terminate — and a small heap turns that into an early, cheap death that
#: ForgeWorkerPool restarts, instead of one worker dragging the machine down
#: hours into a run. The price is a handful of GC crashes per overnight run,
#: which is accepted: a crashed worker costs the game it was playing (cut, no
#: game-end marker) and nothing else. Raising it hides the pathology rather
#: than containing it, and it is paired with the pool's recycle
#: (ForgeWorkerPool._kill_oldest_worker, and with a stop file
#: recycle_seconds) — the two are one measure, not two knobs.
WORKER_XMX = "1200m"


class MatchWorkerConnector:
    """Spawns a single Java MatchWorkerMain process.

    The returned Popen handle can be waited on and terminated by the supervisor.
    """

    def start(
        self, launch: WorkerLaunch, *, log_file: IO[bytes] | None = None,
    ) -> subprocess.Popen:
        """Spawn a MatchWorkerMain Java subprocess as ``launch`` describes
        it and return its Popen handle. ``log_file``: an open binary file
        for the worker's stdout and stderr; None discards them.

        The Forge classpath and the JVM command come from
        ``price_predictor.infrastructure``'s ``forge_classpath`` and
        ``jvm_processes``, looked up on those modules at each start (a test
        patches them there).

        A worker under the stop protocol (a stop file) runs in a process
        group of its own, so the console's Ctrl-C reaches the supervisor
        alone, which asks it to stop at its game's end; one without keeps
        the console's signal.

        Raises:
            ValueError: For a launch :meth:`WorkerLaunch.check` refuses.
            FileNotFoundError: If the JAR is not found or java is not on PATH.
        """
        launch.check()
        cmd = jvm_processes.build_jvm_command(
            main_class="com.pricepredictor.connector.MatchWorkerMain",
            classpath=forge_classpath.build_forge_classpath(),
            options=jvm_processes.JvmOptions(
                system_properties=system_properties(launch), xmx=WORKER_XMX,
            ),
        )
        stdio = log_file if log_file is not None else subprocess.DEVNULL
        group = (graceful_popen_options() if launch.stop.stop_file is not None
                 else {"start_new_session": True})
        return subprocess.Popen(cmd, stdout=stdio, stderr=stdio, **group)
