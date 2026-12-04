"""Extract Forge-side card annotations that the sealed pipeline never sees.

Two annotation sources live in the Forge repo, both hand-maintained by Forge
contributors and both *upstream* of every deck in the training corpus:

1. ``AI:RemoveDeck:{All,Random,NonCommander}`` lines in the card scripts
   (``forge-gui/res/cardsfolder/**/*.txt``). Forge's own deck builders treat
   these as a soft/hard blacklist -- ``CardRanker.getScores`` subtracts 20.0
   from a card's pick score when ``getRemAIDecks()`` is set. Any card the
   Forge builders systematically refuse to play is therefore under-represented
   in the *played* half of the winnability labels, which is how a human-authored
   blacklist can leak into a learned scorer ("blacklist inheritance").

2. The limited draft rankings under ``forge-gui/res/draft/rankings/*.rnk``,
   read by ``forge.gamemodes.limited.ReadDraftRankings`` (via ``DraftRankCache``
   / ``CardRanker.getRawScore``). Each file is one set's human pick order:

       //Rank|Name|Rarity|Set
       #1|Lavalanche|R|ARB
       #2|Behemoth Sledge|U|ARB

   Forge normalizes these to ``rank / max_rank_in_that_set``, i.e. a number in
   (0, 1] where **lower is better** (#1 is the best card in the set). This is
   distilled human limited taste; correlating it with the winnability
   labels tests how much "borrowed human taste" the labels encode.

Output: ``forge_hints.csv`` -- one row per referable card name with

    name                 Forge card name (primary face; split cards also get
                         an "A // B" row so pool/winnability-label spellings join)
    ai_remove_deck       0/1
    ai_remove_deck_kind  All | Random | NonCommander | "" (which flavour)
    draft_rank           mean normalized rank over the sets the card is in
                         (lower = better), empty when unranked
    draft_rank_best      min normalized rank over those sets, empty when unranked
    draft_rank_n_sets    how many .rnk files list the card
    mv                   mana value parsed from the primary ``ManaCost:`` line
    is_creature          0/1 from the primary ``Types:`` line

``mv``/``is_creature`` are carried here (rather than re-derived from the
converted-card corpus) so downstream probes can bucket cards for matched
comparisons without a second pass over 30k files.

Read-only with respect to the Forge repo. CPU only, ~30s for the full scan.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.csvio import write_csv
from _lib.probe_run import add_out_dir_argument, run_probe
from scorer_probes.forge_rankings import (
    add_forge_res_argument,
    rank_key,
    rankings_dir,
    read_rankings,
)

OUT_NAME = "forge_hints.csv"
SMOKE_OUT_NAME = "forge_hints_smoke.csv"
SMOKE_LIMIT = 2000
# The CSV's column contract: d3/d5/d6/d9 and the encoder probes read these.
COLUMNS = ["name", "ai_remove_deck", "ai_remove_deck_kind", "draft_rank",
           "draft_rank_best", "draft_rank_n_sets", "mv", "is_creature"]


def cardsfolder(forge_res: Path) -> Path:
    return forge_res / "cardsfolder"


REMOVE_KINDS = ("All", "Random", "NonCommander")


def parse_mana_cost(cost: str) -> float | None:
    """Mana value from a Forge ``ManaCost:`` string.

    Tokens are space-separated: bare digits are generic, ``X``/``Y``/``Z`` count
    0, hybrid-with-generic (``2/B``, ``2B``) counts its digit, everything else
    (colored, snow, colorless-C, Phyrexian, hybrid colored pairs) counts 1.
    Crude by design -- it only has to be good enough to bucket cards.
    """
    cost = cost.strip()
    if not cost or cost.lower() == "no cost":
        return None
    total = 0.0
    for tok in cost.split():
        if tok.isdigit():
            total += int(tok)
        elif tok.upper() in ("X", "Y", "Z"):
            continue
        elif tok[0].isdigit():          # "2/B" / "2B" hybrid
            total += int(tok[0])
        else:
            total += 1
    return total


def first(current: str | None, value: str) -> str:
    """A field a script gives once: its first line wins."""
    return value.strip() if current is None else current


@dataclass
class ScriptLines:
    """What one card script says: its face names, its first ``ManaCost:`` and
    ``Types:`` lines, and the ``RemoveDeck`` kinds of its ``AI:`` lines."""

    names: list[str] = field(default_factory=list)
    mana: str | None = None
    types: str | None = None
    kinds: list[str] = field(default_factory=list)

    def read(self, line: str, stats: Counter) -> None:
        if line.startswith("Name:"):
            self.names.append(line[5:].strip())
        elif line.startswith("ManaCost:"):
            self.mana = first(self.mana, line[9:])
        elif line.startswith("Types:"):
            self.types = first(self.types, line[6:])
        elif line.startswith("AI:"):
            self.read_ai(line[3:].strip(), stats)

    def read_ai(self, body: str, stats: Counter) -> None:
        """e.g. ``RemoveDeck:All``; DeckHas/DeckHints are separate keys and
        deliberately ignored."""
        self.kinds.extend(kind for kind in REMOVE_KINDS if body == f"RemoveDeck:{kind}")
        stats[f"ai_line:{body}"] += 1

    def record(self) -> dict:
        return {
            "primary": self.names[0],
            "faces": self.names,
            "kind": self.kinds[0] if self.kinds else "",
            "mv": parse_mana_cost(self.mana or ""),
            "is_creature": int("creature" in (self.types or "").lower()),
        }


def parse_script(path: Path, stats: Counter) -> dict | None:
    """One script's record; None when it is unreadable or names no card."""
    lines = ScriptLines()
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                lines.read(line.rstrip("\n").rstrip("\r"), stats)
    except OSError:
        stats["unreadable"] += 1
        return None
    stats["files_parsed"] += 1
    if not lines.names:
        stats["no_name_line"] += 1
        return None
    if lines.kinds:
        stats["scripts_with_removedeck"] += 1
        stats[f"removedeck_{lines.kinds[0]}"] += 1
    return lines.record()


def scan_card_scripts(folder: Path, limit: int | None = None) -> tuple[list[dict], Counter]:
    """Parse every card script; one record per script file."""
    stats: Counter = Counter()
    paths = sorted(folder.rglob("*.txt"))
    stats["files_found"] = len(paths)
    if limit:
        paths = paths[:limit]
    records = [rec for path in paths if (rec := parse_script(path, stats)) is not None]
    return records, stats


def build_rows(records: list[dict], ranks: dict[str, list[float]]) -> tuple[list[dict], Counter]:
    stats: Counter = Counter()
    rows: dict[str, dict] = {}

    def emit(name: str, rec: dict) -> None:
        name = name.strip()
        if not name or name in rows:
            return
        vals = ranks.get(rank_key(name), [])
        if vals:
            stats["rows_with_rank"] += 1
        rows[name] = {
            "name": name,
            "ai_remove_deck": int(bool(rec["kind"])),
            "ai_remove_deck_kind": rec["kind"],
            "draft_rank": f"{sum(vals) / len(vals):.6f}" if vals else "",
            "draft_rank_best": f"{min(vals):.6f}" if vals else "",
            "draft_rank_n_sets": len(vals),
            "mv": "" if rec["mv"] is None else f"{rec['mv']:g}",
            "is_creature": rec["is_creature"],
        }

    for rec in records:
        emit(rec["primary"], rec)
        # Split / DFC / adventure cards are referenced elsewhere by the joined
        # "A // B" spelling; give that form its own row with the same hints.
        if len(rec["faces"]) == 2:
            emit(" // ".join(rec["faces"]), rec)
            stats["joined_face_rows"] += 1

    matched_keys = {rank_key(n) for n in rows}
    stats["ranking_names_unmatched"] = sum(
        1 for k in ranks if k not in matched_keys)
    return list(rows.values()), stats


def main() -> int | None:
    ap = argparse.ArgumentParser(description=__doc__)
    add_forge_res_argument(ap)
    add_out_dir_argument(ap)
    ap.add_argument("--out", type=Path, default=None,
                    help=f"CSV output path (default: {OUT_NAME} in --out-dir, "
                         f"{SMOKE_OUT_NAME} with --smoke)")
    ap.add_argument("--limit", type=int, default=None,
                    help="max card scripts to scan (default: all)")
    ap.add_argument("--smoke", action="store_true",
                    help=f"scan {SMOKE_LIMIT} scripts, write {SMOKE_OUT_NAME}")
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    limit = args.limit if args.limit is not None else (SMOKE_LIMIT if args.smoke else None)
    out = args.out or args.out_dir / (SMOKE_OUT_NAME if args.smoke else OUT_NAME)
    out.parent.mkdir(parents=True, exist_ok=True)

    cards, rankings = cardsfolder(args.forge_res), rankings_dir(args.forge_res)
    print(f"cardsfolder : {cards}")
    print(f"rankings    : {rankings}")
    ranks, rstats = read_rankings(rankings)
    print(f"rankings    : {rstats['rnk_files']} .rnk files, "
          f"{rstats['ranking_entries']} entries, "
          f"{rstats['ranking_editions']} editions, "
          f"{rstats['ranking_distinct_names']} distinct names "
          f"(malformed {rstats['malformed']}, bad rank {rstats['bad_rank']})")

    records, cstats = scan_card_scripts(cards, limit)
    print(f"card scripts: {cstats['files_parsed']} parsed of "
          f"{cstats['files_found']} found"
          + (f" (limit {limit})" if limit else "")
          + f"; {cstats['no_name_line']} with no Name: line")

    rows, bstats = build_rows(records, ranks)
    write_csv(out, rows, COLUMNS)
    print_summary(out, rows, bstats)


def share(n: int, rows: list[dict]) -> str:
    return f"{n} ({100 * n / max(len(rows), 1):.1f}%)"


def print_summary(out: Path, rows: list[dict], bstats: Counter) -> None:
    n_rem = sum(r["ai_remove_deck"] for r in rows)
    n_rank = sum(1 for r in rows if r["draft_rank"] != "")
    print(f"\nwrote {out}  ({len(rows)} rows)")
    print(f"  ai_remove_deck=1        : {share(n_rem, rows)}")
    for kind in REMOVE_KINDS:
        n = sum(1 for r in rows if r["ai_remove_deck_kind"] == kind)
        print(f"    RemoveDeck:{kind:<13}: {n}")
    print(f"  draft_rank present      : {share(n_rank, rows)}")
    print(f"  is_creature=1           : {sum(r['is_creature'] for r in rows)}")
    print(f"  mv present              : {sum(1 for r in rows if r['mv'] != '')}")
    print(f"  joined 'A // B' rows    : {bstats['joined_face_rows']}")
    print(f"  ranking names with no card script: "
          f"{bstats['ranking_names_unmatched']}")
    both = [r for r in rows if r["ai_remove_deck"] and r["draft_rank"] != ""]
    print(f"  ranked AND blacklisted  : {len(both)}")


if __name__ == "__main__":
    sys.exit(main())
