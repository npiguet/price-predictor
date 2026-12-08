# November 10, 2026 — Collection review decisions

**TL;DR:** I resumed the gen-3 collection review, and two reviewers plus two
verifiers returned Python-side findings. I then settled three design questions.

I started from the review handoff file. Claude ran two read-only Opus
reviewers over the Python collection code, then a fresh verifier on each
report to try to disprove the findings. The worst surviving one was a crash:
`collect-variants` writes `loadable.txt` inside the variant folder, and the
next run would copy it into Forge's shared custom-cards folder as if it were a
card script. Forge's card database would then fail to build, and every Forge
JVM on the machine would die at startup and be restarted forever. Gen-2's old
`loadable.txt` is still in the default variant directory, so the first gen-3
variant run would have triggered it. Claude also found that coverage counting
credits `turn_action` records, which were 37% of the counts in a real shard,
so a card that is only drawn and never cast can be marked satisfied.

I asked why random-seat games are thrown out of the held-out round, and I
wasn't convinced by the answer. The spec keeps only Forge-AI games in the
card-disjoint validation stratum, but the design record's reason argues for
having some Forge-AI games, not for excluding the rest. Random seats cast
the cards the AI never does, and 142 held-out texts had zero games last time.
I decided to keep their records, which needs a spec change.

On sampling rates, I hadn't realised the strata differed. The special, zone
and plain rates exist for a reason, since we don't need many samples of "you
can't play that card from the graveyard", so they stay. But the rates have to
be the same or close in every stratum, both during collection and in the
corpus build. Claude flagged that `build-corpus` reshapes only the training
stratum to the class mix, so validation may see a different mix. That check
is parked for whoever next touches `build-corpus`.

For variants, I wanted the history before deciding, so Claude pulled the
gen-1 design notes, where they are one of five memorization countermeasures.
I then asked whether variants could fill rule coverage gaps too, and said the
protection-quality swap is probably one case of something steerable by the
collection stats. Claude agreed: about 85 short rule gaps already have a
card-level operation in the catalogue. I asked whether interventional forks
already cover that role. They don't: forks force abilities onto the stack but
can't change card text. The interventions do run inside variant games, so the
two combine. I decided on two rounds, one covering every eligible script and
one steered by `rule-counts`. It is a new feature, so it needs spec and tasks
before code.

I left the `src/effects` review out, since there is enough on the plate, and
asked how to start a fresh session on the fixes. Claude suggested the first
session write only the spec changes and tasks.
