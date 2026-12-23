"""The command a draft worker is started with."""

from __future__ import annotations

import subprocess
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from draft.domain.agent_mix import format_agent_mix
from draft.infrastructure.draft_worker._worker import DraftWorker
from forge_runner.jvm import JvmOptions, bind_to_this_process, build_jvm_command


@dataclass(frozen=True, kw_only=True)
class DraftWorkerLaunch:
    """How a worker drafts.

    Attributes:
        agent_mix: agent names and weights; each drafter's agent is drawn from them.
        set_code: the set of every draft; None draws a random one per draft.
        external_agents: the agent names whose picks the worker asks for.
        required_agent: the agent name every pod has at least one drafter of, one being
            replaced when the draw gave none (spec 021 FR-003); None leaves the draw as
            it is.
        run_id: names the worker's log.
        log_dir: where a worker with ``external_agents`` appends its diagnostics
            (``worker-<run_id>.log``, FR-015); no other worker keeps a log.
    """

    agent_mix: list[tuple[str, int]]
    set_code: str | None = None
    external_agents: frozenset[str] = frozenset()
    required_agent: str | None = None
    run_id: str | None = None
    log_dir: Path | None = None


def start_draft_worker(launch: DraftWorkerLaunch) -> DraftWorker:
    """Start a worker. It is bound to this process, so a hard kill of the caller does not
    leave it drafting. Raises ``FileNotFoundError`` when the connector JAR is not built."""
    command = build_jvm_command(
        main_class="com.pricepredictor.connector.DraftWorkerMain",
        options=JvmOptions(system_properties=_system_properties(launch), xmx="1200m"),
    )
    with _diagnostics(launch) as stderr:  # the worker keeps its own handle on the log
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE if launch.external_agents else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=stderr,
            text=True,
            encoding="utf-8",   # worker emits UTF-8; don't fall back to the
            errors="replace",   # platform codec (cp1252 on Windows) and choke
            bufsize=1,          # on accented card names
            start_new_session=True,
        )
    bind_to_this_process(process)
    return DraftWorker(process)


def _system_properties(launch: DraftWorkerLaunch) -> dict[str, str]:
    properties = {"draft.agent.mix": format_agent_mix(launch.agent_mix)}
    if launch.set_code is not None:
        properties["draft.set"] = launch.set_code
    if launch.external_agents:
        properties["draft.external.agents"] = ",".join(sorted(launch.external_agents))
    if launch.required_agent:
        properties["draft.required.agent"] = launch.required_agent
    return properties


def _diagnostics(launch: DraftWorkerLaunch):
    """Where the worker's stderr goes: its log, or nowhere."""
    if not launch.external_agents:
        return nullcontext(subprocess.DEVNULL)
    launch.log_dir.mkdir(parents=True, exist_ok=True)
    return open(launch.log_dir / f"worker-{launch.run_id or 'run'}.log", "a", encoding="utf-8")
