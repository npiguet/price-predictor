"""P0b — the per-card nameable-feature table: labels x parsed text features.

One row per card in ``cards-win-rates.txt``, joining the label columns with
features parsed from the card's converted text: mana-cost breakdown (MV,
per-color pips, generic, {X}, hybrid/Phyrexian), type-class flags, statline,
keyword flags (one flag for the keyword on the card's own static lines and
one for a mention anywhere in the text), phrase/archetype regex flags,
text-shape counts, and the big-tribe flag. This is the feature source behind
the nameable-feature comparison in ``s_r18*.py`` and the flag columns
``probe_lib.load_frame`` and ``l_analyze`` merge into the join table.

Reads the label file (``--win-rates``) and the converted cards
(``--cards-path``); writes ``card_table.pkl`` into ``--out-dir``.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_lib as pl  # noqa: E402
from _domain.card import Card  # noqa: E402
from _domain.card_rules import MANA_PRODUCED  # noqa: E402
from _lib.probe_run import add_out_dir_argument, run_probe  # noqa: E402

from price_predictor.domain.card_text import ConvertedCardText  # noqa: E402
from price_predictor.domain.value_objects import ManaCost, mana_cost_symbols  # noqa: E402

OUT_NAME = "card_table.pkl"

# ---------------- mana cost parsing ----------------

def parse_cost(cost: str | None) -> dict:
    """MV (CR 202.3), generic, X, symbol count, pips per colour (each symbol
    toward each of its colours, as devotion counts them, CR 700.5; ``pip_c``
    the symbols payable with {C}) and the hybrid/Phyrexian flags of a mana
    cost line."""
    symbols = mana_cost_symbols(cost or "")
    mana = ManaCost.parse_braces(cost)
    if mana is None:
        mana = ManaCost.parse("0")
    parts = [set(s.upper().split("/")) for s in symbols]
    return dict(mv=mana.total_mana_value, generic=float(mana.generic_mana),
                has_x=int(mana.has_x), n_sym=len(symbols),
                **{f"pip_{c.lower()}": sum(c in p for p in parts) for c in "WUBRGC"},
                hybrid=int(mana.has_hybrid), phyrexian=int(mana.has_phyrexian))


# ---------------- text features ----------------

KEYWORDS = [
    "flying", "lifelink", "vigilance", "first strike", "double strike",
    "deathtouch", "trample", "haste", "reach", "defender", "menace",
    "hexproof", "indestructible", "ward", "protection from", "flash",
    "shroud", "prowess", "fear", "intimidate", "shadow", "skulk",
    "horsemanship", "can't be blocked",
]
KW_COL = {k: "kw_" + re.sub(r"[^a-z]+", "_", k).strip("_") for k in KEYWORDS}

# canonical combat keywords used for the count feature
COMBAT_KW = ["flying", "lifelink", "vigilance", "first strike", "double strike",
             "deathtouch", "trample", "haste", "reach", "menace"]

PHRASES = {
    # ---- removal / interaction ----
    "ph_destroy_target_creature": [r"destroy target (?:\w+ )*creature"],
    "ph_exile_target_creature": [r"exile target (?:\w+ )*creature"],
    "ph_uncond_removal": [r"destroy target creature\b", r"exile target creature\b"],
    "ph_cond_removal": [r"destroy target (?:attacking|blocking|tapped|nonblack|nonwhite|"
                        r"artifact|enchantment) creature",
                        r"target creature with (?:flying|power|toughness)",
                        r"destroy target creature with"],
    "ph_damage_any_target": [r"damage to any target"],
    "ph_damage_target_creature": [r"damage to target creature"],
    "ph_fight": [r"\bfights?\b"],
    "ph_edict": [r"sacrifices? a creature"],
    "ph_minus_pt": [r"gets -\d"],
    "ph_tap_target": [r"tap target creature"],
    "ph_sweeper": [r"destroy all creatures", r"each creature gets -\d", r"exile all creatures",
                   r"destroy all (?:\w+ )*creatures"],
    "ph_lockdown_aura": [r"enchanted creature can't attack", r"enchanted creature doesn't untap",
                         r"enchanted creature can't block"],
    "ph_counterspell": [r"counter target"],
    # ---- card flow ----
    "ph_draw_a_card": [r"draw a card"],
    "ph_draw_multi": [r"draw (?:two|three|four|five|x) cards"],
    "ph_scry": [r"\bscry\b", r"\bsurveil\b", r"look at the top"],
    "ph_discard": [r"discards? (?:a|two|three|\d) cards?"],
    "ph_mill": [r"\bmills?\b", r"puts? the top \w+ cards? of (?:their|his or her) library into"],
    # ---- lifegain ----
    "ph_gain_life": [r"you gain \d+ life", r"gain \d+ life"],
    # ---- tricks / pumps ----
    "ph_pump_eot": [r"gets \+\d+/\+\d+ until end of turn"],
    "ph_aura_pump": [r"enchanted creature gets \+\d"],
    "ph_counters_plus": [r"\+1/\+1 counter"],
    # ---- tokens ----
    "ph_create_token": [r"create (?:a|an|one|two|three|x|\d+) .*token"],
    # ---- mana ----
    "ph_add_mana": [r":\s*add " + MANA_PRODUCED],
    "ph_search_basic_land": [r"search your library for a (?:basic )?land"],
    # ---- triggers ----
    "ph_etb": [r"when cardname enters"],
    "ph_dies_trigger": [r"when cardname dies"],
    "ph_attack_trigger": [r"whenever cardname attacks"],
    # ---- mechanics ----
    "ph_cycling": [r"\bcycling\b", r"landcycling"],
    "ph_kicker": [r"\bkicker\b", r"multikicker"],
    "ph_morph": [r"\bmorph\b", r"megamorph"],
    "ph_equip": [r"\bequip\b"],
    "ph_modal": [r"choose one"],
    "ph_sacrifice_self": [r"sacrifice cardname"],
    "ph_damage_to_you": [r"deals \d+ damage to you", r"you lose \d+ life"],
    "ph_echo_upkeep": [r"\becho\b", r"cumulative upkeep",
                       r"at the beginning of your upkeep, sacrifice"],
    "ph_enters_tapped": [r"enters tapped"],
    "ph_loyalty": [r"loyalty"],
}
PHRASE_RE = {k: [re.compile(p) for p in v] for k, v in PHRASES.items()}

# Flags the label-side analysis needs on top of the phrases: the fog class, a
# mana-rock refinement and the flying grants. Matched line by line (``.`` and
# ``[^\n]`` stop at a line end) over the text without its name line.
LINE_PHRASES = {
    "ph_fog": [r"prevent all combat damage", r"prevent all damage that would be dealt"],
    "ph_prevent_damage": [r"\bprevent\b.*\bdamage\b"],
    "ph_tap_for_mana": [r"\{t\}[^\n]*:\s*add " + MANA_PRODUCED],
    "ph_flying_grant": [r"gains? flying", r"has flying", r"have flying"],
}
LINE_PHRASE_RE = {k: [re.compile(p) for p in v] for k, v in LINE_PHRASES.items()}

BIG_TRIBES = ("dragon", "angel", "demon", "sphinx", "hydra", "giant", "wurm", "titan")


TYPE_FLAGS = ("creature", "land", "instant", "sorcery", "artifact", "enchantment",
              "planeswalker", "aura", "equipment", "vehicle", "legendary", "basic")
# The lines that say what a card is rather than what it does.
STAT_KEYS = ("name", "mana cost", "types", "power toughness")
ABILITY_KEYS = ("spell", "triggered", "activated", "static")
_LEADING_NUMBER = re.compile(r"^-?\d+")


def _leading_number(value: str) -> float:
    """A power or toughness's leading integer (``1+*`` reads 1), else 0."""
    m = _LEADING_NUMBER.match(value.strip())
    return float(m.group(0)) if m else 0.0


def statline(card: Card) -> tuple[float, float]:
    """``(power, toughness)`` by leading integer; NaN without a P/T."""
    if not card.pt or "/" not in card.pt:
        return np.nan, np.nan
    power, tough = card.pt.split("/", 1)
    return _leading_number(power), _leading_number(tough)


def type_columns(card: Card) -> dict:
    """The type-class flags, the type-word count and the big-tribe flag."""
    return dict(n_types=len(card.type_words),
                **{f"is_{t}": int(card.has_type(t)) for t in TYPE_FLAGS},
                big_tribe=int(any(card.has_type(tr) for tr in BIG_TRIBES)))


def shape_columns(card: Card) -> dict:
    """The text-shape counts: lines, words, ability lines."""
    body_lines = [e.value for e in card.entries if e.key not in STAT_KEYS]
    return dict(n_lines=len(card.lines), n_body_lines=len(body_lines),
                n_words=len(" ".join(card.lines).split()),
                n_body_words=len(" ".join(body_lines).split()),
                n_abilities=sum(len(card.values(k)) for k in ABILITY_KEYS))


def phrase_columns(card: Card) -> dict:
    """The keyword flags (on the card's own static lines, and anywhere in its
    text), the combat-keyword count and the phrase flags."""
    statics = " ".join(card.statics)
    full = " ".join(card.lines)
    unnamed = "\n".join(ln for ln in card.lines if not ln.startswith("name:"))
    f = {}
    for k, col in KW_COL.items():
        f[col] = int(k in statics)
        f[col + "_anywhere"] = int(k in full)
    f["kw_count"] = sum(1 for k in COMBAT_KW if k in statics)
    f.update({col: int(any(p.search(full) for p in pats)) for col, pats in PHRASE_RE.items()})
    f.update({col: int(any(p.search(unnamed) for p in pats))
              for col, pats in LINE_PHRASE_RE.items()})
    return f


def class_columns(card: Card) -> dict:
    """The card classes ``_domain.Card`` names, for the probes that cut on them."""
    return {"mana_rock": int(card.is_mana_rock), "vanilla": int(card.is_vanilla),
            "combat_trick": int(card.is_combat_trick)}


def colour_columns(f: dict) -> dict:
    """The colour counts of a row's cost columns."""
    n_colors = sum(1 for c in "wubrg" if f[f"pip_{c}"] > 0)
    return dict(n_colors=n_colors, pips_total=sum(f[f"pip_{c}"] for c in "wubrg"),
                is_gold=int(n_colors >= 2), is_colorless_cost=int(n_colors == 0))


def parse_card(card: Card) -> dict:
    """The card's row of the card table."""
    cost_line = card.field("mana cost")
    f = parse_cost(cost_line)
    f["has_cost_line"] = int(cost_line is not None)
    f.update(type_columns(card))
    f["power"], f["toughness"] = statline(card)
    f.update(shape_columns(card))
    f.update(phrase_columns(card))
    f.update(colour_columns(f))
    f.update(class_columns(card))
    return f


def main() -> int | None:
    ap = argparse.ArgumentParser(description=__doc__)
    pl.add_cards_arguments(ap)
    add_out_dir_argument(ap)
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def card_rows(labels: pd.DataFrame, cards_path: Path) -> list[dict | None]:
    """Each labelled card's row, None for a card without converted text.

    The join table's own name index, not ConvertedCardLocator, whose prefix
    search mis-joins a handful of names (see probe_lib).
    """
    exact, aggressive = pl.build_name_index(cards_path)
    paths = [pl.resolve_card_file(name, exact, aggressive)[0] for name in labels["card_name"]]
    return [None if p is None else parse_card(Card(ConvertedCardText.from_file(p)))
            for p in paths]


def feature_frame(rows: list[dict | None], index: pd.Index) -> pd.DataFrame:
    """The rows as columns in sorted order, NaN where a row lacks one."""
    keys = sorted({k for r in rows if r for k in r})
    return pd.DataFrame([{k: (r.get(k, np.nan) if r else np.nan) for k in keys} for r in rows],
                        index=index)


def print_prevalence(df: pd.DataFrame) -> None:
    """The share of found cards carrying each flag."""
    flags = [c for c in df.columns
             if c.startswith(("kw_", "ph_", "is_")) and not c.endswith("_anywhere")]
    prev = df.loc[df.found, flags].mean().sort_values(ascending=False)
    print("\nflag prevalence (found cards, n=%d):" % df.found.sum())
    print(prev.to_string())


def run(args: argparse.Namespace) -> None:
    labels = pd.read_csv(args.win_rates, sep=";", dtype={"card_name": str})
    rows = card_rows(labels, args.cards_path)
    miss = sum(r is None for r in rows)
    df = pd.concat([labels, feature_frame(rows, labels.index)], axis=1)
    df["found"] = [r is not None for r in rows]
    df["n_in_deck"] = df["wins_when_in_deck"] + df["losses_when_in_deck"]
    df["n_played"] = df["wins_when_played"] + df["losses_when_played"]
    print(f"cards in label file: {len(df)}   text not found: {miss}")
    out = args.out_dir / OUT_NAME
    df.to_pickle(out)
    print("wrote", out)
    print_prevalence(df)


if __name__ == "__main__":
    sys.exit(main())
