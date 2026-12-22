"""A process with no process behind it."""

from __future__ import annotations

import subprocess
import time


class FakeProcess:
    """Fake subprocess.Popen that exits immediately or hangs until terminated."""

    def __init__(self, pid: int = 99, returncode: int = 0, hang: bool = False):
        self.pid = pid
        self.returncode = returncode
        self._hang = hang
        self._terminated = False

    def wait(self, timeout: float | None = None):
        """``Popen.wait``'s signature and its ``TimeoutExpired`` on a timeout."""
        if self._hang:
            self._wait_for_termination(timeout)
        return self.returncode

    def _wait_for_termination(self, timeout: float | None) -> None:
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self._terminated:
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(f"fake process {self.pid}", timeout)
            time.sleep(0.01)

    def terminate(self):
        self._terminated = True

    def kill(self):
        self._terminated = True

    def poll(self):
        return None if (self._hang and not self._terminated) else self.returncode
