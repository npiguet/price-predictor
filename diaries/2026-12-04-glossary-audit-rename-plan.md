# December 4, 2026 — Glossary audit and rename plan

**TL;DR:** I had Claude audit the sealed code against its glossary, which
turned into settling shared vocabulary. I ended the day with a rename plan.

I started by asking which source folder had a glossary its code no longer
matched. Claude pointed at the sealed package, and I had it send subagents
over the whole directory, each with a context of at most about 300k tokens.
Their reports came back as long tables of places where the code said
something the glossary tells you to avoid.

Going through the findings, I rejected a few of Claude's proposals. "Nonbasic
cards" was a made-up term that wasn't clear. The pools file and the
generated-decks file are artifacts of data collection, and I thought their
purpose was obvious. Claude had also flagged a contradiction around the
random seat, and I corrected it: in the sealed package the only random thing
is the deck, and the Forge AI plays it. The random-seat controller exists in
the Java code, but only effects-model matches trigger it. Claude checked and
agreed that no row of the sealed corpora comes from one. I also said the
glossary should define words, not describe behaviour, so lines like "anneals
by default" and "seven by default" came out. On renaming I said everything
may be renamed, since old checkpoints can be read with old code.

Before the other renames, I wrote down the terms I wanted defined: player,
drafter, pod, seat, deck, card pool and builder. I wanted less metaphor and
more concrete vocabulary, so a drafter should not be called a "seat". A card
pool is the general term, with "sealed pool" and "draft pool" as its two
kinds. I also corrected Claude's claim that basic lands are not part of a
pool. Every booster holds at least one land, so a pool usually does contain
basics, but you open six lands at most and need seventeen for a game. I
asked for a simpler phrasing for drafters: "Two instances of the same agent
count as two drafters."

"Variant" was one of the most confusing words in the project for me. Claude
found two meanings: a Forge card script with one parameter changed, and one
version of a rules scenario's board. I suggested calling the first an
"altered card", the community's word for modified paper cards, as in Sharpie
cubes. The second became "scenario variant". The renames that touch record
formats wait for the next collection generation, because the effects corpora
are append-only.

Claude then wrote an execution plan with tick boxes, kept outside the repo,
with a findings file next to it. I answered its open decisions. A
round-robin name doesn't say the scorer is judged by building and playing
real decks, so I asked for a name that does, which became "scorer playtest".
I said the card encoder encodes a whole card, so it wasn't a wrong name. I
disliked "chosen cards" because it clashes with MTG's "choose a card", and
proposed "picked cards" instead. I wanted the colour-feature fix done now,
but only where Forge's script already has a colours line. I preferred
"training set" and "validation set" over any "held-out loss" wording, spelled
out everywhere. The root glossary stays generic, with nothing specific to the
effects package. I also removed a sentence from "Card embedding" that wasn't
a definition. I then asked Claude for a prompt to start a fresh session that
will run the plan.
