# Draft

Trains agents that draft, on drafts the Forge AI and earlier agents took part in. Terms shared with other packages, among them agent, player, card pool, builder and deck, are in the root `GLOSSARY.md`.

## Language

### Drafts

**Drafter**:
An agent taking part in a draft. Two instances of the same agent count as two drafters.
_Avoid_: seat (that is where a drafter sits), player (that is who plays a game)

**Pod**:
The eight drafters of one draft, one at each seat.
_Avoid_: table, draft group

**Seat**:
The position a drafter sits at in a pod. Each seat has two neighbours, one on its left and one on its right.
_Avoid_: drafter (a seat is a place, not the agent at it)

**Draft pick**:
A card a drafter takes from a booster passed to it, or the act of taking it.
_Avoid_: pick (unqualified, where a builder's picked cards are also in play), selection

**Draft pool**:
The card pool one drafter ends a draft with: every card it picked.
_Avoid_: picks, seat's pool
