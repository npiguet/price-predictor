"""Run many Python command lines in one interpreter, each as if it had its own.

A child interpreter per command spends its time importing torch. ``run_all``
starts one child on this file, which runs every command line in turn through
``runpy`` and appends what each did to a results file as it ends.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import os
import runpy
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

#: Seconds one child may run. A command line the tests expect to be refused
#: that starts working instead would otherwise run for ever.
CHILD_SECONDS = 180


@dataclasses.dataclass(frozen=True)
class Ended:
    """How a command line ended. ``code`` is None when it took the interpreter
    down with it, or did not end in time."""

    code: int | None
    stdout: str
    stderr: str


def run_all(command_lines: list[list[str]], cwd: Path) -> list[Ended]:
    """How each command line (the arguments after ``python``) ended, run from
    ``cwd``. One that ends the child is reported as such, and another child
    runs those after it."""
    ended: list[Ended] = []
    while len(ended) < len(command_lines):
        results, last_words = _run_child(command_lines[len(ended):], cwd)
        ended += results
        if len(ended) < len(command_lines):
            ended.append(Ended(None, "", f"it ended or outlasted its interpreter: {last_words}"))
    return ended


def _run_child(command_lines: list[list[str]], cwd: Path) -> tuple[list[Ended], str]:
    """The results one child left, and the end of its own stderr."""
    with tempfile.TemporaryDirectory() as folder:
        results = Path(folder) / "results.jsonl"
        results.touch()
        try:
            child = subprocess.run(
                [sys.executable, __file__, str(results)], input=json.dumps(command_lines),
                cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=CHILD_SECONDS, check=False, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
            last_words = child.stderr[-600:]
        except subprocess.TimeoutExpired:
            last_words = f"not done after {CHILD_SECONDS} s"
        lines = results.read_text(encoding="utf-8").splitlines()
    return [Ended(**json.loads(line)) for line in lines], last_words


def _exit_code(run) -> int:
    """The code the interpreter would exit with, what it would say on stderr."""
    try:
        run()
    except SystemExit as exit_:
        if exit_.code is None or isinstance(exit_.code, int):
            return exit_.code or 0
        print(exit_.code, file=sys.stderr)
        return 1
    except BaseException:  # noqa: BLE001 — a crash is the command's result
        traceback.print_exc()
        return 1
    return 0


def _run_command_line(arguments: list[str], cwd: str) -> None:
    """What ``python <arguments>`` runs: ``-m module ...`` or ``script.py ...``."""
    if arguments[0] == "-m":
        sys.path.insert(0, cwd)
        sys.argv = arguments[1:]
        runpy.run_module(arguments[1], run_name="__main__", alter_sys=True)
        return
    script = os.path.abspath(arguments[0])
    sys.path.insert(0, os.path.dirname(script))
    sys.argv = arguments
    runpy.run_path(script, run_name="__main__")


@contextlib.contextmanager
def _own_interpreter(cwd: str):
    """Undo what a command changed that the next would not find in its own
    interpreter. A module beside a script is forgotten, as two folders of
    scripts can each have one of the same name; the packages stay loaded."""
    path, argv, environment = list(sys.path), sys.argv, dict(os.environ)
    try:
        yield
    finally:
        sys.path[:], sys.argv = path, argv
        os.environ.clear()
        os.environ.update(environment)
        os.chdir(cwd)
        scripts = os.path.join(cwd, "scripts") + os.sep
        for name, module in list(sys.modules.items()):
            if os.path.abspath(getattr(module, "__file__", None) or "").startswith(scripts):
                del sys.modules[name]


def _text_stream() -> io.TextIOWrapper:
    """A stream a command can ``reconfigure`` as it can the real one."""
    return io.TextIOWrapper(io.BytesIO(), encoding="utf-8", newline="\n")


def _written(stream: io.TextIOWrapper) -> str:
    stream.flush()
    return stream.buffer.getvalue().decode("utf-8", errors="replace")


def _run_here(arguments: list[str], cwd: str) -> Ended:
    stdout, stderr = _text_stream(), _text_stream()
    with (
        _own_interpreter(cwd),
        contextlib.redirect_stdout(stdout),
        contextlib.redirect_stderr(stderr),
    ):
        code = _exit_code(lambda: _run_command_line(arguments, cwd))
    return Ended(code, _written(stdout), _written(stderr))


def _main(results: Path) -> None:
    sys.path.pop(0)  # this file's own folder
    cwd = os.getcwd()
    with results.open("a", encoding="utf-8") as out:
        for arguments in json.load(sys.stdin):
            out.write(json.dumps(dataclasses.asdict(_run_here(arguments, cwd))) + "\n")
            out.flush()


if __name__ == "__main__":
    _main(Path(sys.argv[1]))
