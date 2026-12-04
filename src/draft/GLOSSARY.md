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

### Training

**Policy**:
The part of a draft agent that chooses its draft picks: a probability for each card in the booster it holds.
_Avoid_: actor, picker (that is the sealed deck picker)

**Policy loss**:
The part of a draft agent's training loss that trains its policy. In imitation, it measures how far the policy is from the draft picks it imitates. In reinforcement learning, it measures how little probability the policy gives to draft picks that did better than expected. The training loss is everything a trainer minimises: the policy loss plus any other term, such as the error of the agent's estimate of how good its position is. The two are equal only when the policy loss is the sole term, as in gen-3 online training.
_Avoid_: training loss (when only the policy's part is meant), picker loss (that is the sealed deck picker's)
