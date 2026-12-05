# Draft

Trains agents that draft, on drafts the Forge AI and earlier agents took part in. Terms shared with other packages, among them agent, player, card pool, builder and deck, are in the root `GLOSSARY.md`.

## Language

### Drafts

**Drafter**:
An agent taking part in a draft; it ends the draft with a draft pool, a deck built from it and that deck's score. Two instances of the same agent count as two drafters.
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

**Drafts corpus**:
The append-only record of every generated draft: each booster's cards in the order they were picked, and each drafter's agent, deck and deck score.
_Avoid_: draft data

### Training

**Policy**:
The part of a draft agent that chooses its draft picks: a probability for each card in the booster it holds.
_Avoid_: actor, picker (that is the sealed deck picker)

**Critic**:
The part of a draft agent that estimates how much better than the rest of its pod a drafter's deck will score. It chooses nothing; the policy does.
_Avoid_: value head, value function

**Policy loss**:
The term of a draft agent's training loss that trains its policy. The training loss may add other terms, so the two are equal only when the policy loss is the sole term.
_Avoid_: training loss (when only the policy's part is meant), picker loss (that is the sealed deck picker's)

**Policy-critic**:
Training the policy toward the draft picks that turned out better than the critic estimated, while the critic learns from the same drafts. Unlike imitation, it copies no drafter's picks.
_Avoid_: actor-critic (the usual name; here the actor is the policy)

**Imitation**:
Training the policy to make the draft picks that chosen drafters made in a drafts corpus, by default the Forge AI at full strength.
_Avoid_: behaviour cloning, supervised pretraining

**Imitation loss**:
The policy loss of imitation: it grows as the policy gives less probability to the cards the imitated drafters took.
_Avoid_: imit loss, cross-entropy (the formula, not its role)

**Reference**:
In RL training, the frozen copy of the starting checkpoint that a KL penalty keeps the trained policy close to.
_Avoid_: KL anchor, anchor

**Anchor margin**:
In online training, the trained agent's mean deck score minus that of a fixed earlier agent drafting in the same pods, over the most recent drafts.
_Avoid_: margin (unqualified)
