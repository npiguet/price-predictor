"""Stand-ins for what the worker prerequisites check looks for on the machine."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import patch

from forge_runner.jvm import _classpath


@contextmanager
def connector_jar_and_java(java: str | None = "java") -> Iterator[None]:
    """The connector JAR exists, and ``java`` is what PATH gives for it, so
    ``jvm.check_worker_prerequisites`` checks its input files for real."""
    with patch.object(_classpath, "resolve_connector_jar"), \
            patch("shutil.which", return_value=java):
        yield
