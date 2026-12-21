"""Collect the gen-3 collection pilots' figures into the CSV beside the gen-3 record.

    python scripts/effect_gen3_report/build_data.py PILOT_RUN_DIR [PILOT_RUN_DIR ...]

Reads each named pilot run directory (its shards and ``run.json``) and writes one
row per pilot into ``experiments/2026-10-30-effect-model-gen3/data/pilots.csv``:
the stage-3 checks no command prints (every record gen-3, the directed-fork
envelope, SC-004) and the pilot's size and speed. A pilot already in the CSV and
not named on the command line keeps its row, so a pilot whose run directory is
gone keeps its figures.

Games are distinct ``game_id`` values and hours the span of the record
timestamps. SC-004 is read two ways over the live records of each game:

- a triggered ability's effect half holding, as no clause's doing, the move off
  the battlefield that fired that same trigger line;
- one permanent's move off the battlefield filed in two effect halves, one of
  them a trigger's, with no move onto the battlefield between the two.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.paths import REPO  # noqa: E402

from effects.infrastructure.shard_io import iter_shard_lines  # noqa: E402

OUT = REPO / "experiments" / "2026-10-30-effect-model-gen3" / "data" / "pilots.csv"

COLUMNS = [
    "pilot", "workers", "records", "records_generation_3", "games", "games_with_end_marker",
    "hours", "games_per_hour", "gzipped_kb_per_game", "json_mb_per_game", "records_per_game",
    "decision_records_per_game", "directed_fork_records", "directed_fork_records_incomplete",
    "records_directed_outside_directed_forks", "trigger_halves_holding_own_firing_death",
    "leaves_filed_twice_with_a_trigger",
]

#: The record sites whose events move a permanent; a trigger record's firing
#: event and a decision candidate repeat a move another record holds.
_MOVING_KINDS = frozenset({"resolution", "combat", "turn_action", "rewrite"})


@dataclass
class _Move:
    """One move onto or off the battlefield, in a game's write order."""

    counter: int
    record_id: str
    enters: bool
    trigger_half: bool = False
    unattributed: bool = False
    line: tuple = ()


@dataclass
class _Game:
    """One live game's moves per permanent, and the trigger lines its leaves fired."""

    moves: dict[str, list[_Move]] = field(default_factory=lambda: defaultdict(list))
    fired: dict[str, set[tuple]] = field(default_factory=lambda: defaultdict(set))


@dataclass
class _Pilot:
    records: int = 0
    generation_3: int = 0
    json_bytes: int = 0
    decisions: int = 0
    games: set[str] = field(default_factory=set)
    ended: set[str] = field(default_factory=set)
    first: datetime | None = None
    last: datetime | None = None
    directed: int = 0
    directed_incomplete: int = 0
    directed_stray: int = 0
    live: dict[str, _Game] = field(default_factory=lambda: defaultdict(_Game))


def _line_key(record: dict) -> tuple:
    return tuple((a["script_file"], a["face"], a["trait_kind"], a["index_within_kind"])
                 for a in record.get("ability") or [])


def _is_trigger_half(record: dict) -> bool:
    line = _line_key(record)
    return record["kind"] == "resolution" and bool(line) and line[0][2] == "trigger"


def _events(record: dict) -> list[dict]:
    payload = record.get("payload") or {}
    events = list(payload.get("events") or [])
    events += [payload[side] for side in ("incoming", "outgoing") if payload.get(side)]
    return events


def _battlefield_move(event: dict) -> bool | None:
    """True for a move onto the battlefield, False for one off it, None otherwise."""
    if event.get("type") != "zone_change":
        return None
    params = event.get("params") or {}
    if params.get("to_zone") == "battlefield":
        return True
    if params.get("from_zone") == "battlefield":
        return False
    return None


def _is_site(record: dict, kind: str, subkind: str) -> bool:
    return record["kind"] == kind and record.get("subkind") == subkind


def _note_stamp(pilot: _Pilot, record: dict) -> None:
    """Widen the pilot's span of record timestamps to ``record``'s."""
    stamp = datetime.fromisoformat(record["timestamp"].replace("Z", "+00:00"))
    pilot.first = stamp if pilot.first is None else min(pilot.first, stamp)
    pilot.last = stamp if pilot.last is None else max(pilot.last, stamp)


def _note_envelope(pilot: _Pilot, record: dict, size: int) -> None:
    pilot.records += 1
    pilot.json_bytes += size
    pilot.generation_3 += record.get("generation") == 3
    pilot.games.add(record["game_id"])
    if _is_site(record, "turn_action", "game_end"):
        pilot.ended.add(record["game_id"])
    pilot.decisions += _is_site(record, "playability", "decision")
    _note_stamp(pilot, record)


def _note_directed(pilot: _Pilot, record: dict) -> None:
    directed = record.get("directed")
    if record.get("fork_kind") != "directed":
        pilot.directed_stray += directed is not None
        return
    pilot.directed += 1
    pilot.directed_incomplete += not _whole_directed_fork(record, directed)


def _whole_envelope(directed) -> bool:
    """A directed envelope naming both its variant and its operation."""
    return bool(isinstance(directed, dict) and directed.get("variant")
                and directed.get("operation"))


def _whole_directed_fork(record: dict, directed) -> bool:
    """A fork record aimed at a list of entities, with a whole directed envelope."""
    aimed = record.get("fork") is True and isinstance(record.get("aimed_at"), list)
    return aimed and _whole_envelope(directed)


def _note_firing(game: _Game, record: dict) -> None:
    """A trigger record that fired on a move off the battlefield: its line, per subject."""
    event = record["payload"].get("event") or {}
    if not record["payload"].get("fired") or _battlefield_move(event) is not False:
        return
    for subject in event.get("subjects") or []:
        game.fired[subject].add(_line_key(record))


def _battlefield_events(record: dict):
    """``(event, enters)`` for each of ``record``'s moves onto or off the battlefield."""
    for event in _events(record):
        enters = _battlefield_move(event)
        if enters is not None:
            yield event, enters


def _note_battlefield_moves(game: _Game, record: dict) -> None:
    """Each permanent ``record`` moves onto or off the battlefield, in write order."""
    counter = int(record["record_id"].rsplit(".", 1)[1])
    for event, enters in _battlefield_events(record):
        for subject in event.get("subjects") or []:
            game.moves[subject].append(_Move(
                counter, record["record_id"], enters, _is_trigger_half(record),
                event.get("attributed_to") == "unresolved", _line_key(record)))


def _note_moves(pilot: _Pilot, record: dict) -> None:
    if record.get("fork"):
        return
    game = pilot.live[record["game_id"]]
    if record["kind"] == "trigger":
        _note_firing(game, record)
    elif record["kind"] in _MOVING_KINDS:
        _note_battlefield_moves(game, record)


def _holds_own_firing_death(move: _Move, fired: set[tuple]) -> bool:
    """An unattributed leave in a trigger's effect half whose line that leave fired."""
    return not move.enters and move.trigger_half and move.unattributed and move.line in fired


def _sc004(pilot: _Pilot) -> tuple[int, int]:
    """(trigger halves holding their own firing death, leaves filed twice with a trigger)."""
    own = twice = 0
    for game in pilot.live.values():
        for subject, moves in game.moves.items():
            fired = game.fired.get(subject, ())
            own += sum(_holds_own_firing_death(m, fired) for m in moves)
            twice += _filed_twice(sorted(moves, key=lambda m: m.counter))
    return own, twice


def _filed_twice_with_a_trigger(run: list[_Move]) -> bool:
    """A run of leaves filed in more than one record, a trigger's half among them."""
    return len({m.record_id for m in run}) > 1 and any(m.trigger_half for m in run)


def _filed_twice(moves: list[_Move]) -> int:
    """Leaves of one permanent with no enter between them, a trigger's half among them."""
    count, run = 0, []
    for move in moves + [_Move(sys.maxsize, "", True)]:
        if not move.enters:
            run.append(move)
            continue
        count += _filed_twice_with_a_trigger(run)
        run = []
    return count


def _workers(run_dir: Path) -> int | None:
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    found = re.search(r"--workers (\d+)", manifest["commands"][0])
    return int(found.group(1)) if found else None


def measure(run_dir: Path) -> dict:
    pilot = _Pilot()
    shards = sorted(run_dir.glob("*.jsonl.gz"))
    for shard in shards:
        for line in iter_shard_lines(shard):
            record = json.loads(line)
            _note_envelope(pilot, record, len(line.encode("utf-8")) + 1)
            _note_directed(pilot, record)
            _note_moves(pilot, record)
    games = len(pilot.games)
    hours = (pilot.last - pilot.first).total_seconds() / 3600
    own, twice = _sc004(pilot)
    return {
        "pilot": run_dir.name, "workers": _workers(run_dir), "records": pilot.records,
        "records_generation_3": pilot.generation_3, "games": games,
        "games_with_end_marker": len(pilot.ended), "hours": round(hours, 3),
        "games_per_hour": round(games / hours),
        "gzipped_kb_per_game": round(sum(s.stat().st_size for s in shards) / games / 1e3),
        "json_mb_per_game": round(pilot.json_bytes / games / 1e6, 2),
        "records_per_game": round(pilot.records / games),
        "decision_records_per_game": round(pilot.decisions / games, 1),
        "directed_fork_records": pilot.directed,
        "directed_fork_records_incomplete": pilot.directed_incomplete,
        "records_directed_outside_directed_forks": pilot.directed_stray,
        "trigger_halves_holding_own_firing_death": own,
        "leaves_filed_twice_with_a_trigger": twice,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+", type=Path, metavar="PILOT_RUN_DIR",
                        help="a pilot's run directory")
    run_dirs = parser.parse_args().run_dirs
    rows = {}
    if OUT.exists():
        with open(OUT, newline="", encoding="utf-8") as f:
            rows = {row["pilot"]: row for row in csv.DictReader(f)}
    for run_dir in run_dirs:
        print(f"reading {run_dir}", flush=True)
        rows[run_dir.name] = measure(run_dir)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows[name] for name in sorted(rows))
    print(f"wrote {OUT.relative_to(REPO)}: {len(rows)} rows")


if __name__ == "__main__":
    main()
