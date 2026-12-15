# Effects

Learns what each card ability does in play, from effect records collected in Forge games. Terms shared with other packages are in the root `GLOSSARY.md`.

## Language

### Cards

**Altered card**:
A card that exists only in this project: a real card's Forge card script with one parameter changed, or with the change a scenario variant names written into it. It is converted and played like any other card.
_Avoid_: variant, card variant, variant card, perturbed card

**Held-out text**:
An ability text kept out of training, chosen by its wording alone, so that the effect model can be scored on texts it has never seen.
_Avoid_: holdout text, holdout key (in prose)

**Held-out card**:
A card that carries a held-out text and is held out because of it: no game it takes part in is trained on.
_Avoid_: holdout card, test card, excluded card (that is the sealed term for any card no booster may contain)

### Model

**Effect model**:
The model this package trains: the ability encoder, which turns each ability line into an ability embedding, and the effect predictor, which reads it.

**Ability embedding**:
The fixed-width vector the ability encoder makes of one ability line: all the effect predictor knows of that ability's text.
_Avoid_: e (in prose), card embedding (that is a whole card's)

**Effect predictor**:
The part of the effect model that predicts, from a game state and one ability's ability embedding, what that ability does in that state: a trunk with a head for each kind of effect.
_Avoid_: effect head

**Affected**:
The effect predictor's output for each entity giving the probability that the ability changed that entity (P(affected)). The entity fields trained only where an entity was affected are the affected-only fields, and reading one unconditionally multiplies it by P(affected).
_Avoid_: gate, affected gate (its former names; gate 1, gate 2 and gate 3 are the evaluation gates, a different thing)

**Ability cache**:
The ability embeddings of every ability line of the converted cards, computed once and stored so that other models read them instead of running the ability encoder.
_Avoid_: embedding cache, per-ability embedding cache

### Collection

**Effect record**:
What a collector writes for one event or decision of a game: the game state just before it and what came of it. The effect model is trained on them one by one.
_Avoid_: record (unqualified, where a drafts corpus record is also in play)

**Fork**:
A copy of a live game that a collector plays on, changed or not, to record what would happen there, leaving the live game untouched.

**Directed fork**:
A fork changed by one of a directed rule's scenario variants and played on to the end of its turn, so that its effect records show the polarity the rule lacks.

**Random player**:
A player of a collected game that makes some of its decisions at random instead of as the Forge AI would, so that the effect records show abilities used in ways the Forge AI never would.
_Avoid_: random seat (seat is a draft term), random AI, off-policy player

### Rules scenarios

**Scenario**:
A board situation written down for one Comprehensive Rules rule: the cards in each zone, the decisions taken on it, and what the rule makes happen.
_Avoid_: test case, example

**Scenario variant**:
One version of a scenario's board: the scenario as written (the base variant), or one differing from it by one fact.
_Avoid_: variant (unqualified), delta

**Polarity**:
Whether a scenario variant shows its rule applying (fires), not applying (does not fire) or neither (other).
_Avoid_: side (that is a place in a match)

**Directed rule**:
A rule whose collection takes directed forks to fill the polarity its effect records lack.
_Avoid_: directed-fork rule, steered rule, listed rule
