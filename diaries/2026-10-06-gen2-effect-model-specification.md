# October 6, 2026 — Gen-2 effect model specification

**TL;DR:** I turned the gen-2 effect-model design records into a root spec and
a spec-kit feature (024), then settled about twenty open design questions
through clarify, plan, tasks and analyze. The feature is ready to implement.

The morning started with a side question about upgrading the immitch docker
container, then went straight back to the gen-2 design. Two open items in the
review loop got decided. For the knowledge probes I asked whether fitting both
the MLP and the linear probe would cost much more than training the model.
Claude's answer was that the encoder runs once over the probe records and
both probes then fit on stored vectors, so the extra cost is small next to a
training run. I chose to fit both, with the MLP's share as the headline since
the game agent reads `e` through non-linear layers. For the paired-prose loss
I said to drop it: gen-2 only serves cards implemented in Forge, so every card
has a script and the loss has nothing to do.

Then I had Claude write a normative spec under specs/ from the two records.
Its first version was a different style from the other root specs, so I asked
it to look at the existing ones and match them (and not to use the
superpowers skill). After that I started the spec-kit spec 024 from it and ran
clarify rounds. Most of the day was me making design calls in small steps.

On the random seat, I decided that when the Forge AI would play something,
the seat draws among the playable options, and when Forge would pass but
something is playable, the seat plays according to the global random
probability. A random draw never passes while anything is playable. I also
said there would be no gen-1 shards at all: gen-2 gets a corpus collected
from scratch, so the old data cannot contaminate it. Later I changed an answer
I had given too fast: a randomly drawn play now has every casting choice
(targets, modes, X, costs) drawn at random, with only mana payment left to the
AI. When Claude worried that skipping the AI's computation would leave the
random seat without legality records, I asked whether the real problem was
just how `what_if` gets set. It was not, but my instinct led to a better
design: the random seat writes its own records through the same emitters the
hooks use, stamped `what_if = false` directly. I accepted that every priority
the seat receives gets its own random draw, since most of the time nothing
legal is playable anyway.

Several of the decisions were about what the model should see. For the
value head's mana-cost targets I first leaned toward including the card's
mana cost in spell lines, then moved to leaving it out: the cost belongs to
the whole card, and the trunk can work it out from the sequence of abilities
and positions. Claude measured that adding it per line would raise distinct
ability texts from 30,629 to 40,696, which supported the choice. For charms I
proposed exposing a root ability plus one ability per mode, linked by extra
positional information. Claude found that most of this already existed as
rows in the trunk's sequence, and we settled on a root line with only its own
script, option lines with each mode's chain, and a learned option-kind
embedding. I also asked that choose-two charms record each chosen mode's
resolution independently if Forge allows it, and it does.

On the corpus side I picked a text cap that counts repeated copies, so a
short family goes back to collection instead of replaying the same cards.
SVar labels get renumbered by position, since Forge scripts use 3,488 distinct
label names and 2,355 of them appear once. The holdout mask covers every run
of digits so that `GE3` and `GE4` share a template, except chain labels. The
`TokenScript$` values split on underscores.

The tokenization of script keys went back and forth. I first said keys like
`ConditionCompare$` should stay whole, then asked to keep every key in the
vocabulary so rare ones would not become `[UNK]`. After reading a bit of
SpellAbilityCondition, I changed my mind: these keys are built from a small
set of shared parts, so splitting on camel case is better. The vocabulary
build now seeds every part.

I had the root spec and both experiment records edited so the human-readable
spec matches the agent-readable one. Plan and tasks followed (130 tasks), and
the analyze pass found two constitution problems and several inconsistencies.
The main one was that `actor_player` changes meaning on playability records,
with no marker saying which meaning a shard uses. The fix is to treat a shard
carrying `random_seat` as gen-2 and have every reader refuse a mixed set. I
told Claude to apply all fifteen remediations, then committed, leaving 132
tasks.
