# Effects

Learns what each card ability does in play, from effect records collected in Forge games. Terms shared with other packages are in the root `GLOSSARY.md`.

## Language

### Cards

**Altered card**:
A card that exists only in this project: a real card's Forge card script with one parameter changed, or with the change a scenario variant names written into it. It is converted and played like any other card.
_Avoid_: variant, card variant, variant card, perturbed card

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
