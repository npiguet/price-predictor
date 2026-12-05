# Sealed

Builds 40-card sealed decks from sealed pools. It collects Forge-played sealed matches, learns from them which cards and which decks win, and builds decks with what it learned. Terms shared with other packages are in the root `GLOSSARY.md`.

## Language

### Pools and decks

**Sealed pool**:
The card pool one player opens for a sealed event: six boosters of one set.
_Avoid_: booster pool, card pool (that is the general term, which also covers a draft pool)

**Sealed-legal set**:
A set a sealed pool can be opened from: one whose draft or play booster holds at least twelve cards, other than an Un-set or a set Forge types as online-only.
_Avoid_: eligible set, sealed-viable set

**Excluded card**:
A card no booster may contain.
_Avoid_: banned card, held-out card (that is the effects package's reason for excluding one)

**Manabase heuristic**:
The rule that fills a deck's remaining slots with basic lands, in proportion to the colored pips of its nonland cards' mana costs.
_Avoid_: land fill, basic-land balancer

### How decks are built

**Forge-built deck**:
A deck built by one of the four Forge build methods: forge-best, forge-3sub, forge-8sub or random.
_Avoid_: baseline deck, Forge deck (unqualified)

**forge-best**:
The deck Forge's own sealed deck builder makes from the pool.
_Avoid_: Forge's optimal deck

**forge-3sub, forge-8sub**:
The forge-best deck with three, or eight, of its nonland cards or nonbasic lands swapped for pool cards of the same card type.
_Avoid_: perturbed deck, mutated deck

**random** (build method):
Twenty-three nonland cards drawn at random from the pool, with basic lands matched to their pips.
_Avoid_: random baseline

**Generated deck**:
A deck a trained sealed model built, by deck search with a deck scorer or by a deck picker's pick walk, recorded with a deck label.
_Avoid_: scorer-built deck (pickers build them too), self-play deck

**Deck label**:
The name a batch of generated decks is recorded under, which stands as their build method in every match they play; usually the generation that built them, such as gen-2.
_Avoid_: method tag, generation tag

### Matches and corpora

**Side A, side B**:
The two places in a match. Side A's deck is chosen first; side B's comes from a different sealed pool of side A's set and never has the same cards as side A's.
_Avoid_: player 1 and player 2 (a player is the agent at a side), seat (that is a draft term)

**Mirror match**:
A match whose two decks hold the same cards in the same copy counts.
_Avoid_: duplicate match, same-deck match

**Self-play match**:
A match in which at least one deck is a generated deck, so that the next deck scorer learns from decks its predecessors built.
_Avoid_: refinement match, gen-N match

**Match-outcomes corpus**:
The append-only record of every collected match: its set, both decks and their build methods, the winner of each game and which side played first in it.
_Avoid_: match data, training matches

**Cards-played corpus**:
The append-only record of every collected game: for each side, which of its deck's nonbasic cards were played and which were not, the winner and which side played first.
_Avoid_: card-play log

**Played card**:
A card of a side's deck at least one copy of which entered the stack or the battlefield during the game.
_Avoid_: cast card (lands are played without being cast), used card

### Winnability labels

**Winnability label**:
One of the nine numbers per card that sum up how its decks fared in the cards-played corpus, over the games in which the card was in a side's deck: the play score, the draw score, the played rate, the cast lift and one color lift per color. The sealed encoder learns to predict them.
_Avoid_: card label, card win rate, card score

**Play score**:
Over the games the card's side played first with the card in its deck, the games won with the card played minus the games lost with the card played, per game. A card never played scores zero, however its decks fared.
_Avoid_: win rate on the play, score (unqualified)

**Draw score**:
The play score's counterpart over the games the card's side drew first.
_Avoid_: win rate on the draw

**Played rate**:
The share of the games with the card in its deck in which the card was played, which depends on the Forge AI as well as on the card.
_Avoid_: cast rate, play rate

**Cast lift**:
The card's side's win rate in games where the card was played, minus the win rate in games where it stayed in the deck unplayed.
_Avoid_: played lift, impact

**Color lift**:
For one color, how much better the card's decks fare with it played when they hold that color than over all its games.
_Avoid_: color synergy, color affinity

**Raw label, shrunk label**:
A winnability label as observed, and the same label pulled toward neutral by counting imaginary even games beside the real ones, so that a rarely seen card cannot take an extreme value.
_Avoid_: smoothed label, regularised label

**Shrinkage strength**:
How many imaginary even games a shrunk label counts.
_Avoid_: prior strength, k (in prose)

### Card encoders

**Card encoder**:
Whichever encoder turns converted cards into the card embeddings the deck scorer and the deck picker read: the sealed encoder or, in its place, the price encoder.
_Avoid_: BERT, text encoder

**Sealed encoder**:
The card encoder the sealed package trains for itself, by predicting each card's winnability labels and the words masked out of its converted card.
_Avoid_: sealed BERT, winnability encoder, card encoder (when this one is meant)

**Label head**:
A head of the sealed encoder whose outputs predict winnability labels: one head for each of the four scalar labels, and one with five outputs for the color lifts.
_Avoid_: regression head, head (unqualified)

**Deterministic features**:
The fixed list of numbers read straight off a converted card rather than learned: whether it is a land; its mana cost's pips by color, colorless and generic mana, X count and mana value; its colors; the colors and amount of mana it produces; and its power, toughness and starting loyalty.
_Avoid_: game features, det features, hand-built features (that is the price package's sklearn model)

### Deck scorer

**Match margin**:
How many more games a match's winner won than its loser, by which scorer training can weigh the match.
_Avoid_: game margin, win margin

**Scorer accuracy**:
The share of the validation set's matches in which the deck scorer scores the winner's deck above the loser's.
_Avoid_: validation accuracy, val_acc

**Phase A**:
Deck scorer training on stored card embeddings, the card encoder left as it is.
_Avoid_: frozen phase, Phase 1 (that numbers the sealed pipeline's stages)

**Phase B**:
Deck scorer training that also fine-tunes the card encoder, starting from a Phase A scorer.
_Avoid_: unfrozen phase, joint training, Phase 2

### Building decks with a scorer

**Deck search**:
Building a deck from a card pool by changing one card at a time toward a higher deck score, then filling it with the manabase heuristic.
_Avoid_: greedy builder, greedy search, SA builder

**Restart**:
One of several deck searches over the same pool from different starting decks, of which the highest-scored result is kept.
_Avoid_: retry, seed

**Color-pair restarts**:
One restart per two-color pair, each starting from nonland cards of only those two colors.
_Avoid_: color seeding, guild restarts

### Building decks with a picker

**Pick walk**:
Reading a deck off a deck picker's ranking: its top cards down to the 23rd nonland card, then basic lands from the manabase heuristic.
_Avoid_: pick decomposition, § 1.1 walk

**Training scorer**:
The deck scorer, left unchanged, whose deck scores the deck picker is trained to maximise.
_Avoid_: reward model, frozen scorer

**Picker reward**:
The deck score the training scorer gives one of the deck picker's decks, less its basic lands.
_Avoid_: return, reward (unqualified)

**Validation reward**:
The mean picker reward of the pick-walk decks of the validation set's pools.
_Avoid_: held-out reward, val reward

**Auditor scorer**:
A second deck scorer, never trained against, whose ranking of the deck picker's decks is compared with the training scorer's to catch a picker that pleases only its training scorer.
_Avoid_: audit scorer, cross-scorer

**Reference picker**:
An earlier deck picker, left unchanged, that a new picker is penalised for drifting away from.
_Avoid_: anchor picker, prior picker

**Pool-quality head**:
The deck picker's head that predicts a pool's mean picker reward, a training aid that takes no part in building a deck.
_Avoid_: aux head, auxiliary head

### Evaluation

**Scorer playtest**:
Measuring a deck scorer by playing the decks deck search builds with it against forge-best decks from the same fresh sealed pools.
_Avoid_: round-robin evaluation (round robin is only how the decks are paired), eval run, scorer evaluation

**Pool delta**:
For one pool of a scorer playtest, its scorer deck's win rate minus its forge-best deck's, each over all the matches the deck played, counted in games or in matches.
_Avoid_: per-pool delta, win-rate delta
