# November 11, 2026 — Sealed glossary extraction

**TL;DR:** I had Claude extract a domain glossary for the sealed module and
promote shared terms to the root glossary. It also surfaced several places where
the price glossary disagreed with the sealed code.

The whole day was one request: use the domain-modeling skill to write a glossary
for `sealed`, keep it consistent with the existing `price_predictor` glossary,
and move any concept both modules use into the root glossary. Claude read the
sealed domain code, wrote the root glossary, wrote about fifty sealed terms, and
trimmed the price glossary so the two stopped overlapping. It committed the
result without pushing.

The more useful part was where the price glossary turned out to be wrong for
sealed. It claimed one vocabulary is shared by every model, but sealed and
effects each build their own from the same cards, so the root entry now says
that. The "pooled card vector" was defined as max plus mean, which only fits the
price encoder, so the root entry went general and the max-plus-mean detail moved
under the price encoder. Card names also differ: the sealed corpora use Forge's
names, where a double-faced or adventure card is named by its front face alone,
so "Forge card name" became its own root term next to "canonical name".

Claude flagged four calls I may want to overrule. The sealed terms are "scorer
accuracy" and "held-out reward" rather than val_acc and validation reward,
because the price glossary already bans "validation split". "Deck search"
replaces "greedy builder", since `build-decks` uses simulated annealing by
default. "Nonland card" replaces "spell", since a spell in the rules is a card
on the stack. And the price encoder could arguably move to the root. I hadn't
answered any of these by the end of the session.

Claude also noted that `src/sealed/CLAUDE.md` still uses the old wording, and
that `src/price_predictor/CLAUDE.md` still says the price vocabulary is "read by
every package". It offered to rewrite the sealed one in the glossary's terms.
