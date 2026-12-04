"""The run manifest: ``run.json``, the provenance record of one run directory.

Every command that writes files keeps one in its run directory — the
command's output directory argument, or the directory holding its output
file argument — as ``.claude/skills/artifact-layout/SKILL.md`` lays it out:
written at the command's start with ``status: "running"``, completed at its
end with ``finished`` or ``failed``, and on a resumed or restarted command
(a ``run.json`` already there) extended with the new command line rather
than replaced. ``invocations`` keeps one entry per command line in
``commands``: its own commits, start, end and outcome, and whatever the
command adds while it runs (:func:`annotate_run`); the top-level ``commits``
and ``started`` stay the run's first command's. ``purpose``, ``continues``,
``superseded_by`` and the operator's statuses (``keep``, ``scratch``, ``superseded``) belong to the
operator: a command never writes them, and closing a run re-reads the file
so an edit made while it ran survives. A command that fails having written
nothing — a flag refused at startup, a missing input — leaves no trace: the
manifest goes, and so do the directories made for it.

The manifest is bookkeeping, never a reason to stop: every failure to read
or write it is logged as a warning and the command goes on. Writes go to a
temporary file renamed over ``run.json``, so a reader never sees half of one.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MANIFEST_NAME = "run.json"
#: The statuses a command writes; any other was set by the operator.
COMMAND_STATUSES = frozenset({"running", "finished", "failed"})
#: The exit code a command returns when Ctrl-C stopped it.
INTERRUPTED_EXIT = 130
_GIT_TIMEOUT_SECONDS = 60
_SUMMARY_LIMIT = 300

PathLike = str | os.PathLike[str]


def repository_root() -> Path:
    """The checkout this package runs from, else the working directory."""
    candidate = Path(__file__).resolve().parents[3]
    return candidate if (candidate / ".git").exists() else Path.cwd()


def git_output(repository: Path, *args: str) -> str | None:
    """``git`` output in ``repository``, or None when git fails or is absent."""
    try:
        result = subprocess.run(
            ["git", "-C", str(repository), *args], capture_output=True, text=True,
            timeout=_GIT_TIMEOUT_SECONDS, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def read_commits(repo_root: Path, forge_dir: Path | None = None) -> dict[str, Any]:
    """``{"repo", "forge", "dirty"}``: each checkout's short HEAD, ``forge``
    None when ``../forge`` is no checkout, and ``dirty`` true when either
    working tree has uncommitted changes to tracked files."""
    forge_dir = Path(repo_root).parent / "forge" if forge_dir is None else Path(forge_dir)
    checkouts = [Path(repo_root)] + ([forge_dir] if (forge_dir / ".git").exists() else [])
    shas = [git_output(checkout, "rev-parse", "--short", "HEAD") for checkout in checkouts]
    dirty = any(
        bool(git_output(checkout, "status", "--porcelain", "--untracked-files=no"))
        for checkout, sha in zip(checkouts, shas, strict=True) if sha is not None
    )
    return {"repo": shas[0], "forge": shas[1] if len(shas) > 1 else None, "dirty": dirty}


def _quote(argument: str) -> str:
    return f'"{argument}"' if not argument or any(c.isspace() for c in argument) else argument


def command_line(
    argv: Sequence[str] | None = None, *, module: str | None = None,
    script: PathLike | None = None, repo_root: Path | None = None,
) -> str:
    """The command as typed: ``python -m <module> …`` or ``python <script> …``,
    the script relative to the repository root, ``argv`` the arguments after it."""
    argv = sys.argv[1:] if argv is None else argv
    if module is not None:
        program = f"-m {module}"
    else:
        program = _repo_relative(
            Path(script if script is not None else sys.argv[0]),
            repo_root or repository_root(), Path.cwd(),
        )
    return " ".join(["python", program, *(_quote(str(arg)) for arg in argv)])


def _repo_relative(path: Path, repo_root: Path, cwd: Path) -> str:
    """``path`` relative to the repository root where it lies inside it, else absolute."""
    resolved = (path if path.is_absolute() else cwd / path).resolve()
    try:
        return resolved.relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _summary(error: BaseException) -> str:
    """``Type: first line of the message``, cut to a readable length."""
    message = str(error).strip().splitlines()
    text = f"{type(error).__name__}: {message[0]}" if message else type(error).__name__
    return text[:_SUMMARY_LIMIT]


def _outcome(exit_code: int, error: BaseException | None, message: str | None) -> str:
    if isinstance(error, KeyboardInterrupt):
        return "interrupted"
    if error is not None:
        return f"exit {exit_code}: {_summary(error)}"
    if message:
        return f"exit {exit_code}: {message.strip().splitlines()[0][:_SUMMARY_LIMIT]}"
    if exit_code == INTERRUPTED_EXIT:
        return f"exit {exit_code}: interrupted"
    return f"exit {exit_code}"


@dataclass(frozen=True)
class ManifestOptions:
    """Where a :class:`RunManifest` finds what it records, each defaulting to
    the running process's own: the ``repo_root`` checkout (else the one this
    package runs from), its ``forge_dir`` sibling checkout, the ``cwd`` a
    relative run directory is under, and the ``clock`` the timestamps read."""

    repo_root: Path | None = None
    forge_dir: Path | None = None
    cwd: Path | None = None
    clock: Callable[[], datetime] | None = None


@dataclass(frozen=True)
class RunCommand:
    """One command's run, as :func:`run_recorded` records it: its ``command``
    line and the ``inputs`` it reads (paths, ``None`` ones left out);
    ``create`` false leaves a run directory that does not exist yet without a
    manifest; ``reason``, a function called once the body has returned, gives
    why a nonzero code was a refusal (the outcome carries it); ``options``
    go to the :class:`RunManifest`."""

    command: str
    inputs: Iterable[PathLike | None] = ()
    create: bool = True
    reason: Callable[[], str | None] | None = None
    options: ManifestOptions = field(default_factory=ManifestOptions)


@dataclass(frozen=True)
class ScriptRun:
    """One script's run, as :func:`run_script` records it: the ``script`` path,
    its ``argv`` (``sys.argv[1:]`` when None), the ``inputs`` it reads and
    whether ``create`` makes the run directory."""

    script: PathLike
    argv: Sequence[str] | None = None
    inputs: Iterable[PathLike | None] = ()
    create: bool = True


class RunManifest:
    """The ``run.json`` of one run directory, opened at a command's start and
    closed at its end. Neither call raises."""

    def __init__(
        self, run_dir: PathLike, options: ManifestOptions = ManifestOptions(),
    ) -> None:
        repo_root, cwd = options.repo_root, options.cwd
        self._repo_root = Path(repo_root) if repo_root is not None else repository_root()
        self._cwd = Path(cwd) if cwd is not None else Path.cwd()
        self._forge_dir = options.forge_dir
        self._clock = options.clock or (lambda: datetime.now().astimezone())
        run_dir = Path(run_dir)
        self.run_dir = run_dir if run_dir.is_absolute() else self._cwd / run_dir
        self.path = self.run_dir / MANIFEST_NAME
        self._document: dict[str, Any] | None = None
        #: The directories made for the manifest, deepest first.
        self._created: list[Path] = []
        #: This command's entry in ``invocations``.
        self._invocation: int | None = None

    def start(
        self, *, command: str, inputs: Iterable[PathLike | None] = (), create: bool = True,
    ) -> None:
        """Write the manifest, or extend the one already there (a resume).

        ``create`` false leaves a run directory that does not exist yet
        without a manifest: the command's output is a tree it expects to find.
        """
        try:
            self._document = self._start(command, inputs, create)
        except Exception as error:  # noqa: BLE001 — bookkeeping never stops a run
            logger.warning("%s not written: %s", self._label(), error)
            self._document = None

    def finish(
        self, *, exit_code: int, error: BaseException | None = None, message: str | None = None,
    ) -> None:
        """Close the run: ``finished`` on exit 0, else ``failed``, with how it
        ended — the exit code, and the exception's or ``message``'s first line."""
        if self._document is None:
            return
        ok = exit_code == 0 and error is None
        try:
            if not ok and self._wrote_nothing():
                self._remove()
                return
            self._complete(ok, _outcome(exit_code, error, message))
        except Exception as failure:  # noqa: BLE001 — bookkeeping never stops a run
            logger.warning("%s not completed: %s", self._label(), failure)

    def _complete(self, ok: bool, outcome: str) -> None:
        """Write the end of the run into the manifest as it is on disk now."""
        assert self._document is not None
        document = self._read() or self._document
        if document.get("status") in COMMAND_STATUSES or "status" not in document:
            document["status"] = "finished" if ok else "failed"
        document["ended"] = self._now()
        document["outcome"] = outcome
        entry = self._entry(document)
        if entry is not None:
            entry["ended"], entry["outcome"] = document["ended"], document["outcome"]
        self._write(document)

    def annotate(self, **fields: Any) -> bool:
        """Add ``fields`` to this command's invocation entry; True when written.
        The file is re-read first, so an operator's edit survives."""
        if self._document is None:
            return False
        try:
            document = self._read() or self._document
            entry = self._entry(document)
            if entry is None:
                return False
            entry.update(fields)
            self._write(document)
            self._document = document
        except Exception as failure:  # noqa: BLE001 — bookkeeping never stops a run
            logger.warning("%s not annotated: %s", self._label(), failure)
            return False
        return True

    # ── internals ───────────────────────────────────────────────────────

    def _entry(self, document: dict[str, Any]) -> dict[str, Any] | None:
        """This command's invocation entry in ``document``, if it is there."""
        invocations = document.get("invocations")
        if self._invocation is None or not isinstance(invocations, list):
            return None
        if self._invocation >= len(invocations):
            return None
        entry = invocations[self._invocation]
        return entry if isinstance(entry, dict) else None

    def _new_invocation(self, command: str, commits: dict[str, Any], started: str) -> dict:
        return {
            "command": command, "commits": commits, "started": started,
            "ended": None, "outcome": None,
        }

    def _start(
        self, command: str, inputs: Iterable[PathLike | None], create: bool,
    ) -> dict[str, Any] | None:
        if self.run_dir.resolve() == self._repo_root.resolve():
            logger.warning(
                "%s not written: the run directory is the repository root", self._label(),
            )
            return None
        if not self.run_dir.is_dir() and not create:
            return None
        self._created = [
            directory for directory in (self.run_dir, *self.run_dir.parents)
            if not directory.exists()
        ]
        self.run_dir.mkdir(parents=True, exist_ok=True)
        listed = self._relative_all(inputs)
        if self.path.exists():
            document = self._extended(command, listed)
            if document is None:
                return None
        else:
            document = self._fresh(command, listed)
        self._write(document)
        return document

    def _extended(self, command: str, listed: list[str]) -> dict[str, Any] | None:
        """The manifest already there with this command added, or None when
        it cannot be read."""
        document = self._read()
        if document is None:
            logger.warning(
                "%s is unreadable; left as it is and not updated by this run",
                self._label(),
            )
            return None
        commands = document.setdefault("commands", [])
        invocations = document.setdefault("invocations", [])
        # A manifest older than ``invocations``: one bare entry per command.
        invocations.extend(
            {"command": earlier} for earlier in commands[len(invocations):]
        )
        commands.append(command)
        invocations.append(self._new_invocation(command, self._commits(), self._now()))
        self._invocation = len(invocations) - 1
        document["status"] = "running"
        known = document.setdefault("inputs", [])
        known.extend(path for path in listed if path not in known)
        return document

    def _fresh(self, command: str, listed: list[str]) -> dict[str, Any]:
        """The manifest of a run directory that has none."""
        commits, started = self._commits(), self._now()
        self._invocation = 0
        return {
            "run": self._relative(self.run_dir),
            "purpose": None,
            "status": "running",
            "superseded_by": None,
            "commands": [command],
            "commits": commits,
            "inputs": listed,
            "continues": [],
            "started": started,
            "ended": None,
            "outcome": None,
            "invocations": [self._new_invocation(command, commits, started)],
        }

    def _wrote_nothing(self) -> bool:
        """Whether this run made the run directory and put nothing but the manifest in it."""
        return bool(self._created) and all(
            entry.name == MANIFEST_NAME for entry in self.run_dir.iterdir()
        )

    def _remove(self) -> None:
        """Take back the manifest and the directories made for it."""
        self.path.unlink(missing_ok=True)
        for directory in self._created:
            try:
                directory.rmdir()
            except OSError:
                break

    def _commits(self) -> dict[str, Any]:
        try:
            return read_commits(self._repo_root, self._forge_dir)
        except Exception as error:  # noqa: BLE001
            logger.warning("%s: commits not read: %s", self._label(), error)
            return {"repo": None, "forge": None, "dirty": False}

    def _relative(self, path: PathLike) -> str:
        return _repo_relative(Path(path), self._repo_root, self._cwd)

    def _relative_all(self, paths: Iterable[PathLike | None]) -> list[str]:
        listed: list[str] = []
        for path in paths:
            if path is None or str(path) == "":
                continue
            relative = self._relative(path)
            if relative not in listed:
                listed.append(relative)
        return listed

    def _read(self) -> dict[str, Any] | None:
        try:
            document = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return document if isinstance(document, dict) else None

    def _write(self, document: dict[str, Any]) -> None:
        temporary = self.path.with_name(f".{MANIFEST_NAME}.{os.getpid()}.tmp")
        try:
            temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
            os.replace(temporary, self.path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    def _now(self) -> str:
        return self._clock().isoformat(timespec="seconds")

    def _label(self) -> str:
        return f"run manifest {self.path}"


_active_lock = threading.Lock()
#: The manifests of the commands running in this process, innermost last.
_active: list[RunManifest] = []


def annotate_run(run_dir: PathLike, **fields: Any) -> bool:
    """Add ``fields`` to the invocation entry of the command running in this
    process with ``run_dir`` as its run directory; True when written.

    The code that knows a fact worth keeping (a collector's supervisor run id,
    its resolved caps, the failures its workers logged) is not the code that
    opened the manifest, and never sees it: it names its run directory, and
    a command with no manifest there (a test, a script calling it bare)
    writes nothing. Never raises.
    """
    try:
        wanted = Path(run_dir).resolve()
        with _active_lock:
            manifests = list(_active)
        for manifest in reversed(manifests):
            if manifest.run_dir.resolve() == wanted:
                return manifest.annotate(**fields)
    except Exception as failure:  # noqa: BLE001 — bookkeeping never stops a run
        logger.warning("run manifest of %s not annotated: %s", run_dir, failure)
    return False


def refused_run_ids(run_dir: PathLike) -> dict[str, str]:
    """The runs of ``run_dir`` that stopped for their workers' engine, each
    run id with the reason ``run.json`` kept (``engine_refusal``); none when
    the manifest is absent or unreadable. Their shards were written by workers
    on an engine the run judged unfit, so a later run must not credit them."""
    try:
        document = json.loads((Path(run_dir) / MANIFEST_NAME).read_text(encoding="utf-8"))
        invocations = document.get("invocations", [])
    except (OSError, ValueError, AttributeError):
        return {}
    return {
        str(entry["run_id"]): str(entry["engine_refusal"])
        for entry in invocations
        if isinstance(entry, dict) and entry.get("run_id") and entry.get("engine_refusal")
    }


def run_recorded(
    run_dir: PathLike, body: Callable[[], int | None], recording: RunCommand,
) -> int | None:
    """Run ``body`` with ``run_dir``'s manifest open around it, closed on
    every way out — a return, an exception, ``sys.exit`` and Ctrl-C — and
    hand back whatever ``body`` returned or raised. While ``body`` runs,
    :func:`annotate_run` on ``run_dir`` writes into this command's entry.
    ``recording`` says what the manifest records of the command."""
    manifest = RunManifest(run_dir, recording.options)
    manifest.start(
        command=recording.command, inputs=recording.inputs, create=recording.create,
    )
    with _active_lock:
        _active.append(manifest)
    try:
        return _run_body(manifest, body, recording.reason)
    finally:
        with _active_lock:
            _active.remove(manifest)


def _run_body(
    manifest: RunManifest, body: Callable[[], int | None],
    reason: Callable[[], str | None] | None = None,
) -> int | None:
    try:
        code = body()
    except KeyboardInterrupt as interrupt:
        manifest.finish(exit_code=INTERRUPTED_EXIT, error=interrupt)
        raise
    except SystemExit as exit_:
        _finish_exited(manifest, exit_)
        raise
    except BaseException as error:
        manifest.finish(exit_code=1, error=error)
        raise
    _finish_returned(manifest, code, reason)
    return code


def _finish_exited(manifest: RunManifest, exit_: SystemExit) -> None:
    """Close the run ``body`` left by ``sys.exit``."""
    # Python exits 0 on None, the code on an int, and 1 printing anything else.
    if exit_.code is None or isinstance(exit_.code, int):
        manifest.finish(exit_code=exit_.code or 0)
    else:
        manifest.finish(exit_code=1, message=str(exit_.code))


def _finish_returned(
    manifest: RunManifest, code: int | None, reason: Callable[[], str | None] | None,
) -> None:
    """Close the run ``body`` returned ``code`` from, with its refusal's reason."""
    manifest.finish(exit_code=code or 0, message=reason() if reason and code else None)


def run_script(
    run_dir: PathLike | None, body: Callable[[], int | None], script: ScriptRun,
) -> int | None:
    """:func:`run_recorded` for a script run by path (``python scripts/….py``):
    ``script`` names it and its arguments; a ``run_dir`` of None, an
    invocation writing nothing, runs ``body`` bare. Either way a checkpoint or
    file missing an entry ``body`` needs ends the script with exit 2 and its
    message, as it ends a CLI command."""
    from price_predictor.infrastructure.torch_checkpoint import exit_2_on_missing_entry

    def guarded() -> int | None:
        with exit_2_on_missing_entry():
            return body()

    if run_dir is None:
        return guarded()
    return run_recorded(
        run_dir, guarded,
        RunCommand(
            command_line(script.argv, script=script.script),
            inputs=script.inputs, create=script.create,
        ),
    )
