"""Join per-card empirical labels to converted card text properties (read-only).

Writes ``labels_joined.csv`` (the input of ``rarity_probe.py`` and
``human_rank_probe.py``) and prints the label-level slices.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _domain.card import Card
from _lib import corpora
from _lib.probe_run import add_out_dir_argument, run_probe
from scorer_probes.card_store import FC, CardStore

from sealed.domain import card_embedding_layout as layout

OUT_NAME = "labels_joined.csv"
MIN_IN_DECK = 200      # decks a card was in (wins + losses), for its labels to be used
MIN_CORR_CARDS = 31    # cards with both values, for a correlation
MIN_GROUP_CARDS = 15   # cards in a group, for its means
FEATURES = ["mv", "pips", "colors", "creature", "instant", "sorcery", "artifact", "ench",
            "land", "colorless", "power", "tough", "evasive", "removal", "counter", "draw",
            "lifegain", "scry", "mill", "trick", "aura", "equip", "nkw", "hasx", "hybrid",
            "ntok", "kw_flying", "kw_deathtouch", "kw_lifelink", "kw_first_strike",
            "kw_trample", "kw_haste", "kw_defender", "kw_vigilance", "kw_menace", "kw_flash"]


KEYWORDS = ("flying", "deathtouch", "lifelink", "first strike", "double strike", "trample",
            "menace", "vigilance", "haste", "hexproof", "reach", "defender", "flash")
EVASION = ("flying", "menace", "can't be blocked", "fear", "intimidate", "shadow")
TYPE_COLUMNS = {"creature": "creature", "instant": "instant", "sorcery": "sorcery",
                "artifact": "artifact", "ench": "enchantment", "land": "land",
                "pw": "planeswalker"}
_PT = re.compile(r"^power toughness:\s*(-?\d+|\*)/(-?\d+|\*)", re.M)


def cost_props(card: Card) -> dict:
    """Mana value, coloured pips, colours and {X} from the embedding's
    deterministic block; hybrid and Phyrexian from the cost text."""
    det = card.embedding[-FC:]
    cost = (card.cost_text or "").lower()
    return {"mv": int(round(float(det[layout.MANA_VALUE]))),
            "pips": int(round(float(det[layout.COLOR_PIPS].sum()))),
            "colors": len(layout.card_colors(card.embedding)),
            "hasx": 1 if det[layout.X_COUNT] > 0 else 0,
            "hybrid": 1 if re.search(r"\{[wubrg2]/[wubrg]\}", cost) else 0,
            "phyrex": 1 if re.search(r"\{[wubrg]/p\}", cost) else 0}


def statline(txt: str) -> tuple[float, float]:
    """``(power, toughness)`` of a numeric statline, NaN otherwise (``*``)."""
    pt = _PT.search(txt)
    try:
        return int(pt.group(1)), int(pt.group(2))
    except (AttributeError, ValueError):
        return np.nan, np.nan


def text_props(card: Card) -> dict:
    """The keyword and phrase flags, read anywhere in the text; removal is
    ``Card.is_removal``, a trick ``Card.is_combat_trick``."""
    txt = card.lower
    d = {"kw_" + kw.replace(" ", "_"): 1 if kw in txt else 0 for kw in KEYWORDS}
    d.update(
        evasive=1 if any(k in txt for k in EVASION) else 0,
        removal=int(card.is_removal),
        counter=1 if "counter target spell" in txt else 0,
        draw=1 if re.search(r"draw (a|one|two|three|\w+) card", txt) else 0,
        lifegain=1 if re.search(r"gain \d+ life|gains? \d+ life", txt) else 0,
        scry=1 if "scry" in txt else 0,
        mill=1 if "mill" in txt else 0,
        trick=int(card.is_combat_trick),
        aura=1 if "enchant creature" in txt else 0,
        equip=1 if "equip" in txt else 0,
    )
    return d


def props(card: Card) -> dict:
    """Card properties from the lower-cased converted text; mana value,
    coloured pips and colours from the embedding's deterministic block."""
    txt = card.lower
    d = cost_props(card)
    d.update({col: int(card.has_type(word)) for col, word in TYPE_COLUMNS.items()})
    d["colorless"] = 1 if d["pips"] == 0 and not d["land"] else 0
    d["power"], d["tough"] = statline(txt)
    d.update(text_props(card))
    d["nkw"] = sum(v for k, v in d.items() if k.startswith("kw_"))
    d["ntok"] = len(txt.split())
    return d


def join_labels(args: argparse.Namespace) -> pd.DataFrame:
    """One row per labelled card with converted text and an embedding."""
    store = CardStore(args.cards_path)
    rows = []
    for name, rec in corpora.load_winnability_labels(args.winnability_labels).items():
        card = store.embedded_card(name)
        if card is None:
            continue

        def g(col, rec=rec):
            return np.nan if rec[col] is None else float(rec[col])

        r = {"name": name, "n": g("wins_when_in_deck") + g("losses_when_in_deck"),
             "sp": g("shrunk_play_score"), "sd": g("shrunk_draw_score"),
             "pr": g("shrunk_played_rate"), "cl": g("shrunk_cast_lift"),
             "rsp": g("raw_play_score")}
        r.update(props(card))
        rows.append(r)
    return pd.DataFrame(rows)


def print_correlations(d: pd.DataFrame) -> None:
    targets = ["sp", "sd", "pr", "cl"]
    print(f"\n--- Pearson r, cards in n>={MIN_IN_DECK} decks "
          f"(n/a under {MIN_CORR_CARDS} cards) ---")
    print(f"{'feature':18s}" + "".join(f"{t:>9s}" for t in targets))
    for f in FEATURES:
        line = f"{f:18s}"
        for t in targets:
            sub = d[[f, t]].dropna()
            line += f"{sub[f].corr(sub[t]):9.3f}" if len(sub) >= MIN_CORR_CARDS else "      n/a"
        print(line)


def print_groups(d: pd.DataFrame) -> None:
    print(f"\n--- group means, cards in n>={MIN_IN_DECK} decks "
          f"(too few under {MIN_GROUP_CARDS} cards) ---")

    def grp(mask, label):
        s = d[mask]
        if len(s) < MIN_GROUP_CARDS:
            print(f"{label:28s} n={len(s):5d}  (too few)")
            return
        print(f"{label:28s} n={len(s):5d}  sp={s.sp.mean():+.4f} sd={s.sd.mean():+.4f} "
              f"pr={s.pr.mean():.3f} cl={s.cl.mean():+.4f} mv={s.mv.mean():.2f}")

    grp(d.creature == 1, "creature")
    grp((d.instant == 1), "instant")
    grp((d.sorcery == 1), "sorcery")
    grp((d.instant == 1) & (d.removal == 1), "instant removal")
    grp((d.sorcery == 1) & (d.removal == 1), "sorcery removal")
    grp((d.creature == 0) & (d.removal == 1) & (d.land == 0), "noncreature removal (any)")
    grp(d.counter == 1, "counterspell")
    grp(d.trick == 1, "combat trick")
    grp((d.creature == 0) & (d.draw == 1) & (d.land == 0), "noncreature card draw")
    grp((d.artifact == 1) & (d.creature == 0), "noncreature artifact")
    grp(d.colorless == 1, "colorless (nonland)")
    grp(d.land == 1, "land (nonbasic)")
    grp(d.colors >= 2, "multicolor (gold)")
    grp((d.colors == 1) & (d.creature == 1), "mono-color creature")
    grp(d.aura == 1, "aura")
    grp(d.equip == 1, "equipment-ish")
    grp(d.hasx == 1, "X spell")
    grp(d.hybrid == 1, "hybrid cost")
    grp(d.phyrex == 1, "phyrexian cost")
    grp((d.creature == 1) & (d.kw_flying == 1), "creature w/ flying")
    grp((d.creature == 1) & (d.kw_flying == 0) & (d.nkw == 0), "creature no-kw")


def print_mv_slices(d: pd.DataFrame) -> None:
    print_creature_vs_nonland(d)
    print("\n--- by MV: played_rate & play_score (creatures only) ---")
    c = d[d.creature == 1]
    for mv in range(0, 9):
        s = c[c.mv == mv]
        if len(s) > 20:
            print(f"MV {mv}: n={len(s):4d} sp={s.sp.mean():+.4f} pr={s.pr.mean():.3f} "
                  f"cl={s.cl.mean():+.4f}")


def print_creature_vs_nonland(d: pd.DataFrame) -> None:
    print("\n--- creature vs noncreature spell, matched MV ---")
    for mv in range(1, 8):
        a = d[(d.creature == 1) & (d.mv == mv)]
        b = d[(d.creature == 0) & (d.land == 0) & (d.mv == mv)]
        if len(a) > 20 and len(b) > 20:
            print(f"MV {mv}: creature sp={a.sp.mean():+.4f} (n={len(a):4d})  "
                  f"noncreature sp={b.sp.mean():+.4f} (n={len(b):4d})"
                  f"   pr: {a.pr.mean():.3f} vs {b.pr.mean():.3f}")


def main() -> int | None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cards-path", type=Path, required=True,
                    help="Converted cards with their embeddings.")
    ap.add_argument("--winnability-labels", type=Path, required=True,
                    help="winnability-labels.txt, the winnability labels.")
    add_out_dir_argument(ap)
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    df = join_labels(args)
    print("joined:", len(df), f" with n>={MIN_IN_DECK}:", (df.n >= MIN_IN_DECK).sum(),
          " n>=1000:", (df.n >= 1000).sum())
    print("n_in_deck quantiles:", df.n.quantile([.1, .25, .5, .75, .9]).round(0).to_dict())
    d = df[(df.n >= MIN_IN_DECK) & df.sp.notna()].copy()
    print("\n=== N used:", len(d))
    print_correlations(d)
    print_groups(d)
    print_mv_slices(d)
    out = args.out_dir / OUT_NAME
    d.to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    sys.exit(main())
