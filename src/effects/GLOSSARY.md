# Effects

Learns what each card ability does in play, from effect records collected in Forge games. Terms shared with other packages are in the root `GLOSSARY.md`.

## Language

### Cards

**Altered card**:
A card that exists only in this project: a real card's Forge card script with one parameter changed, or with the change a scenario variant names written into it. It is converted and played like any other card.
_Avoid_: variant, card variant, variant card, perturbed card

**Held-out card**:
A card printing an ability text the effect model is never trained on, kept back so the model can be scored on ability texts it has not seen. No game holding one is trained on.
_Avoid_: holdout card, test card, excluded card (that is the sealed term for any card no booster may contain)

### Collection

**Random player**:
A player of a collected game that, at some of its decisions (what to play, its targets, its attackers and blockers), chooses at random among the legal options instead of as the Forge AI would, and otherwise plays as the Forge AI. It makes the effect records show what abilities do when used in ways the Forge AI never would.
_Avoid_: random seat (seat is a draft term), random AI, off-policy player

### Rules scenarios

**Scenario**:
A board situation written down for one Comprehensive Rules rule: the cards in each zone, the decisions taken on it, and what the rule makes happen.
_Avoid_: test case, example

**Scenario variant**:
One version of a scenario's board. The base variant is the scenario as written; each other one differs from it by one fact. A directed fork can apply that difference to its copy of a live game.
_Avoid_: variant (unqualified), delta

**Polarity**:
Whether a scenario variant shows its rule applying (fires), not applying (does not fire) or neither (other).
_Avoid_: side (that is a place in a match)

**Directed rule**:
A rule whose effect records collection steers toward the polarity they lack: where a live game's board lets the rule happen, a copy of the game is changed by one of the rule's scenario variants and played on. Every other rule gets only the records ordinary play happens to give it.
_Avoid_: directed-fork rule, steered rule, listed rule
