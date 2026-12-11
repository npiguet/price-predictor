"""Entry point for python -m effects."""

import os

#: Thread-pool settings every process of the package runs under, its spawned
#: workers included (they inherit the environment). Each library reads its
#: setting once, when it loads, so they are set before anything imports torch
#: or NumPy; a value already in the environment wins.
#:
#: - ``KMP_BLOCKTIME=0``: Intel OpenMP's threads (torch's CPU pool, one team
#:   per Python thread that runs CPU work) sleep when their job ends instead of
#:   spinning 200 ms for the next. The training process's small CPU jobs come
#:   every few milliseconds, so they never slept: some 30 threads spun on about
#:   20 cores, sharing physical cores with the main thread and the step
#:   workers. Sleeping, a training shard took 3.54 s instead of 4.51.
#: - ``OPENBLAS_NUM_THREADS=1``: NumPy's OpenBLAS reserves a work buffer per
#:   thread, 0.7 GB of committed memory a process at its default 24 threads,
#:   never touched: no process here does its heavy algebra in NumPy.
THREAD_SETTINGS = {"KMP_BLOCKTIME": "0", "OPENBLAS_NUM_THREADS": "1"}

for _name, _value in THREAD_SETTINGS.items():
    os.environ.setdefault(_name, _value)

from effects.infrastructure.cli import main  # noqa: E402 — after the settings above

if __name__ == "__main__":
    main()
