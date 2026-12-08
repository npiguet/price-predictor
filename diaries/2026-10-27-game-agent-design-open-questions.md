# October 27, 2026 — Game agent design open questions

**TL;DR:** A day of questioning the game-playing agent design, no code. Two
value-head ideas became open decisions and chained plays became a gen-2 draft.

*Reconstructed from my prompts and the day's commits; the session transcripts
are gone.*

I spent the day re-reading the game-playing agent design with Claude rather than
building anything. I started by asking for a one-paragraph summary of the agent:
network, inputs and outputs, training curriculum, only the main principles. Then
I kept pulling on the parts I wasn't sure I had in my head. How do we get the
win probability? At runtime, how does the planned technique search? I also asked
for a dozen examples of the 105 other decisions that Forge's heuristics make and
that are going to stay there, and what the planned training stages were.

The useful idea came out of that. I wondered whether the search and value head
could be trained pairwise, as was done to good effect for the sealed deck
builder: show the board from both sides, so the hidden information of each side
is seen in turn, and tell it which player won, to get a score per position.
Claude's analysis, as it ended up in the document, rejected the two-view form.
A deck has no absolute label, so the difference of two scores is what removes
the opponent. A game state already contains both sides, so the winner is an
absolute label and plain log-loss is already its likelihood. Also, the deployed
policy holds only its own hand, so the opponent's view cannot be computed at
play time. Two neighbouring proposals survived. One is an omniscient
teacher, a value
head that sees hidden cards and whose predictions become the target for the
visible head. The other is a sibling-pair loss, which applies the pairwise form
to states one decision apart in seeded games. I asked for both to be written
into the document as things to decide before implementation, because each
changes what the stage-0 recorder and the stage-3 round logger store.

Later in the morning I raised a different concern: the agent has to plan a few
steps ahead, and it is very important that it learns that spells chain, where
one spell or ability depends on the outcome of a previous one. Search might
cover
that, but I wondered whether other techniques handle sequences of choices. I
added that this is probably one of the weak points of the Forge AI. That
afternoon I decided to write it down as something for gen-2 and beyond, not to
fold it into gen-1. The draft says gen-1 can carry out a chain but its training
rarely discovers one. Imitation copies a reflex AI that judges each spell mostly
alone, and sparse single deviations rarely try a setup play together with its
follow-up. The gen-2 plan is a search over short sequences scored at end of
turn, hidden cards re-dealt in every game copy, and one deviated stretch per
game in policy gradient. The gen-1 ceiling probe decides whether it gets built
at all.
