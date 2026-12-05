# Draft

Trains agents that draft, on drafts the Forge AI and earlier agents took part in. Terms shared with other packages, among them agent, player, card pool, builder and deck, are in the root `GLOSSARY.md`.

## Language

### Drafts

**Drafter**:
An agent taking part in a draft, which ends it with a deck built from its draft pool and that deck's deck score, both recorded beside its agent's name in a drafts corpus. Two instances of the same agent count as two drafters.
_Avoid_: seat (that is where a drafter sits), player (that is who plays a game)

**Pod**:
The eight drafters of one draft, one at each drafter.
_Avoid_: table, draft group

**Seat**:
The position a drafter sits at in a pod. Each drafter has two neighbours, one on its left and one on its right.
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

**Critic**:
The part of a draft agent that estimates, from a drafter's position at one of its draft picks, how far the drafter's deck score will end above the mean deck score of the pod's other drafters. It chooses nothing; the policy does.
_Avoid_: value head, value function

**Policy loss**:
The term of a draft agent's training loss that trains its policy. The training loss may add other terms, so the two are equal only when the policy loss is the sole term.
_Avoid_: training loss (when only the policy's part is meant), picker loss (that is the sealed deck picker's)

**Policy-critic**:
Training the policy to favour the draft picks after which the drafter ended better than the critic estimated and to shun those after which it ended worse, the critic being trained on the same drafts. Unlike imitation, it copies no drafter's picks.
_Avoid_: actor-critic (the usual name; here the actor is the policy)

**Imitation**:
Training the policy to make the draft picks that chosen drafters of a drafts corpus made, by default the Forge AI drafting at full strength. It learns only which card each of them took, never how their decks scored.
_Avoid_: behaviour cloning, supervised pretraining

**Imitation loss**:
The policy loss of imitation: it grows as the policy gives less probability to the cards the imitated drafters took.
_Avoid_: imit loss, cross-entropy (the formula, not its role)
