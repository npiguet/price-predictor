"""The text rules the card classes of :class:`~_domain.card.Card` read.

Each rule reads lower-cased converted text. They are kept apart from ``Card``
so a probe that reports by rule (T8's first-match archetype table) can apply
them in its own order.
"""

from __future__ import annotations

import re

# What follows "add" in a mana ability: a mana symbol, maybe after a count or
# "that much" ({G}, six {G}), or mana in words (one mana, X mana, mana equal
# to ...), or "an amount of {G}".
MANA_PRODUCED = r"(?:(?:\w+ ){0,2}\{|(?:\w+ )?mana\b|an amount of)"
TAPS_FOR_MANA = re.compile(r"\{t\}[^\n]*:\s*add " + MANA_PRODUCED)


def taps_for_mana(text: str) -> bool:
    """Whether a line holds a ``{T}`` ability that adds mana."""
    return bool(TAPS_FOR_MANA.search(text))


# A creature-targeting clause can carry a long qualifier ("target nonartifact,
# nonblack creature"), so the patterns allow filler between verb and noun.
CREATURE = r"[^.]{0,70}(creature|permanent)"
TARGET = r"(?:another |up to \w+ |\w+ )?target "

SWEEPER = re.compile(r"(destroy|exile) all|destroy each|exile each creature"
                     r"|(each|all) creatures? gets? -"
                     r"|all creatures get -"
                     r"|deals? [^.]{0,40}damage to each (creature|other creature)"
                     r"|tap all|all creatures? [^.]{0,20}don't untap")
SPOT_KILL = re.compile(r"(destroy|exile|gain control of) " + TARGET + CREATURE)
FIGHT = re.compile(r"fights?\b")
DAMAGE = re.compile(r"deals? [^.]{0,40}damage")
DAMAGE_TARGET = re.compile(r"any target|target" + CREATURE + r"|divided|among")
SHRINK = re.compile(r"(target|enchanted) creature gets -\d|"
                    r"(target|enchanted) creature gets [+-]\d+/-\d")
EDICT = re.compile(r"sacrifices? a creature")
LOCKDOWN = re.compile(r"can't attack or block|can't attack, block|can't block|"
                      r"can't attack|doesn't untap|loses all abilities")
TAP_TARGET = re.compile(r"tap target creature")


def _damage(text: str, carrier: bool) -> bool:
    return bool(DAMAGE.search(text) and DAMAGE_TARGET.search(text))


def _lockdown(text: str, carrier: bool) -> bool:
    return bool(LOCKDOWN.search(text) and (carrier or TAP_TARGET.search(text)))


def _matches(pattern: re.Pattern):
    def rule(text: str, carrier: bool) -> bool:
        return bool(pattern.search(text))
    return rule


# The removal kinds in their first-match order: mass before spot, kill before
# shrink. ``carrier`` says the card can hold a lockdown on its own (an
# artifact or enchantment: an aura, an equipment).
REMOVAL_RULES = (
    ("sweeper", _matches(SWEEPER)),
    ("removal (destroy/exile)", _matches(SPOT_KILL)),
    ("removal (fight)", _matches(FIGHT)),
    ("removal (damage)", _damage),
    ("removal (shrink)", _matches(SHRINK)),
    ("removal (edict)", _matches(EDICT)),
    ("removal (lockdown)", _lockdown),
)


def removal_kind(text: str, carrier: bool) -> str | None:
    """The first removal rule ``text`` matches, None when none does."""
    return next((kind for kind, rule in REMOVAL_RULES if rule(text, carrier)), None)


TRICK_GRANTS = re.compile(
    r"gets \+\d+/[+-]\d+|gains? (indestructible|hexproof|protection|flying|"
    r"first strike|double strike|deathtouch|trample|lifelink|vigilance|menace)|"
    r"gains? protection|can't be blocked|indestructible until|"
    r"has (indestructible|hexproof|protection|flying|first strike|deathtouch|trample)")
PLUS_COUNTERS = re.compile(r"put .{0,40}\+1/\+1 counters? on " + TARGET)
MASS_PUMP = re.compile(r"creatures you control (get \+\d|have )")
FALTER = re.compile(r"can't block this turn")


def _instant_trick(text: str) -> bool:
    return bool(TRICK_GRANTS.search(text) or PLUS_COUNTERS.search(text))


def trick_rule(text: str, instant: bool, carrier: bool) -> bool:
    """T8's combat-trick rules: an instant pumping, protecting or growing a
    creature, a mass pump (Inspired Charge), or a non-artifact,
    non-enchantment "can't block this turn" (Falter)."""
    if instant and _instant_trick(text):
        return True
    return bool(MASS_PUMP.search(text) or (not carrier and FALTER.search(text)))
