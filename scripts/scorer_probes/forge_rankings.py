"""Forge's limited draft rankings: one human pick order per set.

``forge-gui/res/draft/rankings/*.rnk``, read by
``forge.gamemodes.limited.ReadDraftRankings`` (via ``DraftRankCache`` /
``CardRanker.getRawScore``). Each file is one set's pick order::

    //Rank|Name|Rarity|Set
    #1|Lavalanche|R|ARB

Forge normalizes these to ``rank / max_rank_in_that_set``, a number in (0, 1]
where **lower is better**. ``forge_hints.py`` joins them onto its card rows and
``human_rank_probe.py`` compares them with the winnability labels.
"""

from __future__ import annotations

import argparse
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


def add_forge_res_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--forge-res", type=Path, required=True,
                        help="Forge's forge-gui/res: its cardsfolder and draft rankings.")


def rankings_dir(forge_res: Path) -> Path:
    return forge_res / "draft" / "rankings"


def strip_accents(s: str) -> str:
    """ASCII-fold, matching ``StringUtils.stripAccents`` in ReadDraftRankings."""
    return "".join(c for c in unicodedata.normalize("NFKD", s)
                   if not unicodedata.combining(c))


def rank_key(name: str) -> str:
    """Lookup key Forge uses for the rankings map (see getRanking)."""
    return strip_accents(name).replace(" // ", " ").strip()


@dataclass(frozen=True)
class RankingEntry:
    """One line of a set's human pick order."""

    edition: str
    name: str
    rank: int
    rarity: str


def read_ranking_entries(folder: Path) -> tuple[list[RankingEntry], Counter]:
    """Every entry of ``res/draft/rankings/*.rnk``.

    Mirrors ``ReadDraftRankings.readFile``: '//' comments skipped, parsing stops
    at the first blank line, fields are ``#rank|Name|Rarity|Set``.
    """
    stats: Counter = Counter()
    entries: list[RankingEntry] = []
    files = sorted(folder.glob("*.rnk"))
    stats["rnk_files"] = len(files)
    for path in files:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip("\n").rstrip("\r")
                if not line:
                    break                      # Forge stops at the first blank
                if line.startswith("//"):
                    continue
                parts = line.split("|")
                if len(parts) < 4:
                    stats["malformed"] += 1
                    continue
                try:
                    rank = int(parts[0].strip()[1:])
                except ValueError:
                    stats["bad_rank"] += 1
                    continue
                entries.append(RankingEntry(parts[3].strip(), parts[1].strip(), rank,
                                            parts[2].strip()))
    return entries, stats


def edition_sizes(entries: list[RankingEntry]) -> dict[str, int]:
    """Each set's normalizer, as Forge takes it: the largest rank listed for it."""
    sizes: dict[str, int] = {}
    for e in entries:
        sizes[e.edition] = max(sizes.get(e.edition, 0), e.rank)
    return sizes


def read_rankings(folder: Path) -> tuple[dict[str, list[float]], Counter]:
    """``rank_key -> [normalized rank per set]``: Forge's ``rank / set size``,
    in (0, 1] with lower better."""
    entries, stats = read_ranking_entries(folder)
    sizes = edition_sizes(entries)
    by_name: dict[str, list[float]] = defaultdict(list)
    for e in entries:
        if sizes[e.edition] > 0:
            by_name[rank_key(e.name)].append(e.rank / sizes[e.edition])
    stats["ranking_entries"] = len(entries)
    stats["ranking_editions"] = len(sizes)
    stats["ranking_distinct_names"] = len(by_name)
    return dict(by_name), stats
