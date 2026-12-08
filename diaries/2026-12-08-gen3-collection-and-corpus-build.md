# December 8, 2026 — Gen-3 collection and corpus build

**TL;DR:** I finished the gen-3 effects quickstart through stage 5 (all
collection runs) and stage 6's corpus build, with the selection-set freeze under
way. Along the way Claude re-judged every rule against the gen-3 model.

I started this stretch mid-quickstart, having done stages 0 to 3 by hand and not
knowing what stage 4 was. It turned out not to be a command at all: it is a
maintenance job Claude runs, re-judging which of the 1,647 mechanical rules the
model can learn. I had only done the mechanical commands of stage 3, so I asked
Claude to do the follow-up my own notes described, and my pilot became the first
entry in the gen-3 record's results section. Since the earlier gen-3 runs were
deleted, I told Claude to drop what no longer had a source, and the surviving
material moved to Background and Description.

For the re-judging, a one-packet trial with Opus verifying cost about 226k
tokens, and extrapolated to roughly 14 million. I asked for a cheaper shape:
Sonnet verifies and logs divergences, undecided lines and problems to a file,
then Opus settles all the findings in one pass. That ran in about 96 minutes.
The result was that the model as built can learn 1,268 of 1,647 rules (505 for
gen 2), against about 1,550 the plan promised. I decided the gap names should go
in an auxiliary data file with a short summary paragraph in the record. I also
allowed one exceptional Fable agent to settle 26 rules that had stopped being
learnable; it found 7 were rerun mistakes. I chose to retire the "learnable
after gen 3" forecast, fix the scenario faults now, and cut the designation
output columns down to the two anything actually writes. The final figure was
1,275 learnable and 372 not.

For stage 5 I skipped the fork-fidelity step, having done it before, and asked
how to set the any-target card list. The old list had been deleted with the old
runs, so Claude regenerated it with a new script and got 240 cards, matching the
old count. I left the full-strength run overnight. Its directed forks looked
healthy, and the depleted run, which I let go for about 24 hours, filled more of
them naturally. I pushed back when Claude called the per-run reset of fork
probabilities "not all bad": it was working as designed, with the list of never-
hit rules shrinking from 15 to 7. I also noticed Claude's 100,000-game figure
was only a sizing example, not a target, so we decided from coverage.

The coverage rounds ended in minutes after an hour of counting earlier shards.
The untargeted altered-card round covered about 15,900 altered cards and lost
one worker to a Forge stack overflow. After `rule-counts`, I agreed to drop 12
rules from the directed-fork list, leaving 33. The steered round then ended on
its own, retiring most rules for lack of gain. Stage 5 closed at about 17.2
million records.

In stage 6 I questioned Claude's estimate that training would be most of the
records, since I expected the caps to discard most; I was right. Training came
out at 916,984 records, set by the scarce rewrite records, while validation held
about 1.75 million, nearly twice as much. I was worried per-epoch validation
would be slow, but it only scores a 2,048-record sample. I chose to keep this
corpus as is, since I can't judge the class mix until I've seen a trained model,
and started the freeze.
