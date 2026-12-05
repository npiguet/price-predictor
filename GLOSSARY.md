# MTG models

Machine-learning models for Magic: The Gathering built on the Forge engine. This glossary holds the terms more than one package uses; each package's own terms are in the `GLOSSARY.md` beside its code.

## Language

### Card text

**Forge card script**:
A card as Forge's own script describes it, in Forge's scripting syntax. The input to conversion, never to a model.
_Avoid_: raw card, Forge card, card file

**Converted card**:
A card rewritten from its Forge card script into the project's own plain-text form: one header line per characteristic, then one ability line per ability, one block per face. Every model in the project reads cards in this form.
_Avoid_: LLM-friendly format, output card, card text file

**Header line**:
A converted card line stating one characteristic: name, mana cost, colors, types, power and toughness, loyalty, defense or layout, or the card's text that no ability carries (a text line: "CARDNAME can be your commander", "cast CARDNAME only during combat after blockers are declared"). A face has a colors line only when its colors are not its mana cost's, as with a color indicator, a token or a characteristic-defining ability (Ghostfire is colorless).
_Avoid_: property line, metadata line

**Ability line**:
A converted card line carrying one ability's rules text, tagged by its kind: activated, triggered, static, replacement, chapter, level, alternate cost, cost reduction, additional cost, draft, spell, planeswalker or option.
_Avoid_: oracle line, ability text line

**Converted ability text**:
All of a converted card's ability lines taken together. It is the converter's rendering of the rules text, not the card's Oracle text, and the two differ in wording.
_Avoid_: oracle text (that term means the official Oracle wording), ability text (unqualified)

**CARDNAME**:
The placeholder that stands for the card's own name wherever the card refers to itself, so that a card's text says nothing about what the card is called.
_Avoid_: self-reference, ~

### Card names

**Canonical name**:
A card's name as MTGJSON spells it, with both halves for a split card. A card is found by its canonical name ignoring case, and one half's name finds the whole card.
_Avoid_: card key, display name

**Forge card name**:
A card's name as Forge spells it, which is the name every corpus collected from Forge games records the card under: both halves for a split card, the front face alone for a double-faced or adventure card.
_Avoid_: canonical name (that is MTGJSON's spelling), card id

### Tokens and vocabulary

**Vocabulary**:
A fixed list of word-level tokens built from the converted-card corpus, through which a model reads converted cards; a word outside it reads as unknown. Each package that tokenizes cards builds its own.
_Avoid_: vocab (in prose), tokenizer dictionary

**Multi-word keyword**:
A keyword whose name holds a space, such as first strike, which the tokenizer joins into a single token.
_Avoid_: compound keyword, phrase token

**No-mana-cost marker**:
The `none` mana cost a card with no mana cost line is read as, so that a card without a mana cost (a land) is told apart from a card costing {0}.
_Avoid_: mana cost sentinel, null cost

**Pooled card vector**:
A single vector standing for a whole card, made by pooling an encoder's per-token outputs into one.
_Avoid_: CLS vector, card embedding (that also carries the card's deterministic features)

### Training

**Training set**:
The examples a model is trained on.
_Avoid_: train split, training split, train set

**Validation set**:
The examples a model is never trained on, on which the model is scored and, for a model trained in epochs, its best checkpoint chosen.
_Avoid_: held-out split, held-out set, test set, val set

**Starting checkpoint**:
The checkpoint whose weights a new training run starts from, with a fresh optimizer and its epochs counted from zero. Resuming a run instead continues that same run from its own last checkpoint.
_Avoid_: bootstrap, warm start, seed checkpoint

**Head**:
An output layer that a model puts on top of what it computes in common; each of its outputs is one prediction, and one head can have several.
_Avoid_: output (for the layer itself)

### Agents, card pools and decks

**Agent**:
Whatever makes the choices of a role (drafter, builder or player): the Forge AI, a model the project trained, or a fixed procedure such as the random build method. One agent can fill several roles, and two drafters or two players can be independent instances of the same agent.
_Avoid_: bot, AI (unqualified)

**Player**:
An agent playing a game of Magic. By extension, the game's own object for that participant, with its life total, hand and library.
_Avoid_: seat (that is a draft term), bot

**Card pool**:
The cards a builder builds one deck from, all belonging to one player of the event: a sealed pool or a draft pool.
_Avoid_: pool (unqualified, where a worker pool is also in play), card set

**Builder**:
An agent that builds a deck from a card pool: it chooses which of the pool's cards the deck plays, and adds as many basic lands, from outside the pool, as the deck needs.
_Avoid_: deck generator, deckbuilder

**Build method**:
The name of the builder that builds a deck, as a match records it or a draft run chooses it: one of the four Forge build methods, a generated deck's deck label, the deck picker or deck search.
_Avoid_: generation method, deck method, method tag

**Picked cards**:
The cards of a card pool that a builder picked for a deck. They may include lands, but not the basic lands the builder adds from outside the card pool.
_Avoid_: chosen cards, nonland cards (when lands are among them), spells

**Deck**:
The forty cards, copies counted, that a player plays a game with, identified by which cards and how many copies, not by their order.
_Avoid_: decklist, list, build, card set

**Deck scorer**:
The model that reads a deck, less its basic lands, as an unordered set of card embeddings and gives it a deck score.
_Avoid_: Set Transformer (the architecture, not the model's role), evaluator, value model

**Deck score**:
A deck scorer's output for one deck: a number meaningful only against other decks' scores from the same scorer, the higher-scored deck predicted to win the match.
_Avoid_: rating, deck quality, win probability

**Deck picker**:
The model that reads a whole card pool's card embeddings at once and ranks every card in it, a deck being read off the ranking by the pick walk.
_Avoid_: policy (that is the draft agent's), one-shot builder, picker model

**Card embedding**:
The fixed vector the deck scorer, the deck picker and the draft agent read a card as: a card encoder's pooled card vector for the card followed by the card's deterministic features.
_Avoid_: card vector, embedding (unqualified), npz, ability cache (that is the effects package's)

### Forge play

**Forge AI**:
The Forge engine's own AI, as a player, a drafter or a builder. It plays every game the project collects, except the decisions a random player makes at random.
_Avoid_: Forge (unqualified, when the AI is meant), bot, engine

**Match**:
A best-of-N series of games between two decks.
_Avoid_: game (one game of a match), duel

**Collection run**:
One invocation of a command that plays Forge games and appends what they produce to a corpus; every record it writes carries its run id.
_Avoid_: session, generation (one generation's data spans many runs)

**Worker pool**:
The Forge worker processes one command runs side by side, each playing games in a Java process of its own and replaced when it ends.
_Avoid_: pool (unqualified, where a card pool is also in play)

**Generation**:
One step in a trained model's lineage, numbered from zero. For the deck-building and drafting agents, generation 0 is the Forge AI and each later generation is the agent trained on games its predecessors took part in. Never the name of a feature or a pipeline stage.
_Avoid_: version, round, iteration
