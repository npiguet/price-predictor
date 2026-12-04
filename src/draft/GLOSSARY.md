# Draft

Trains agents that draft, on drafts the Forge AI and earlier agents took part in. Terms shared with other packages, among them agent, player, card pool, builder and deck, are in the root `GLOSSARY.md`.

## Language

### Drafts

**Drafter**:
An agent taking part in a draft. Two drafters are two even when they are independent instances of the same agent.
_Avoid_: seat (that is where a drafter sits), player (that is who plays a game)

**Pod**:
The eight drafters of one draft, one at each seat.
_Avoid_: table, draft group

**Seat**:
The position a drafter sits at in a pod. Each seat has two neighbours, one on its left and one on its right.
_Avoid_: drafter (a seat is a place, not the agent at it)

**Draft pool**:
The card pool one drafter ends a draft with: every card it picked.
_Avoid_: picks, seat's pool
