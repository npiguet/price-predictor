# October 22, 2026 — Gen-3 fields and loss masking

**TL;DR:** I fixed the gen-3 input and output fields and settled how
rebalanced records are masked in training. A forge-connector review and
the effects cleanup ran alongside.

*Reconstructed from my prompts and the day's commits; the session
transcripts are gone.*

The first thing I did in the morning was ask where all the conclusions from
the previous day's work had been recorded, then clear the session. I started
a review of the forge-connector module with fresh eyes: three subagents, each
on a separate concern, followed by adversarial subagents to re-check the
findings. When it came back, I asked what the serial-comma issue was. It was a
small bug in the mana-choice lines the converter synthesizes, and I had Claude
add the fix to the list. The fix went in around noon, along with a batch of
connector and effects fixes. I had finished with some worktrees, so I asked
for them to be removed. I then started the same review again in a fresh
session, and the connector and effects refactor and test commits kept coming
through the evening. Late in the evening I asked how many tasks we had left
overall and wanted a checklist. For the final pass I reminded Claude that
Fable is off-limits.

The main thread of the day was gen-3 of the effect model. The heads map of all
1647 mechanical and legality rules against the model's inputs and outputs was
committed in the small hours. In the afternoon I asked how many new inputs and
outputs the model would gain. I then asked to do that step right away: work
out exactly what the new inputs and outputs are and save them into the rule
sidecars. The first count was 34 inputs and 22 outputs.

While reading it I questioned how floating effects were recorded. They looked
to me like they should be another e vector, not hard numbers or booleans. That
changed the design. A shield, a "can't block this turn" or a cast permission
is an Effect card in Forge's command zone, so it becomes a card slot read like
a permanent. Whatever text can describe is read as lines, links between
objects become edges, and only real state stays numeric. I asked for the shape
of all the new fields to be reviewed in the same pass. The count settled at 33
inputs, 22 outputs and 3 fixes to collection.

Later I raised a training worry. We are going to rebalance the corpus so every
rule has a few examples, but each example carries a pile of other labels
besides the one it is meant to demonstrate. I thought that could unbalance the
corpus we had worked so hard to balance. I asked whether the heads that are
unrelated to the rule can simply be switched off for that example, and whether
this is an established technique or a bad idea of mine. It turned out to be
established, and I decided to write it into the plan. I want to start with a
hard mask, where a record drawn for a rule trains only that rule's outputs, and
mention the soft mask as an option if the hard mask is shown to cause trouble.

I then asked about the soft mask. Is there something in the literature where
we do not train every output, perhaps only the ones that miss a threshold, or
where the gradient on accidental outputs decays faster the nearer they are to
the right answer? The idea was no gradient to heads that are about right, a
little to heads that are very wrong, and a lot to the targeted heads. I said to
go ahead and put it in as a third stage, partly to give myself time to
understand the tradeoffs. That became a thresholded or focal loss on extra
copies only.

Separately, I had Claude review the gen-2 improvements and knowledge-probes
records, one subagent per axis: chart clarity, the feature-workflow style
guide, document structure and missing visuals. I told it to work on everything
it could, with one rule: only available data, no new analysis scripts and no
new collection. On the damage-sweep chart I pushed back on one suggestion. I
had asked for every run with at least one point outside the green quadrants to
be de-emphasised, and I liked it that way. The charts were redrawn, new ones
and three diagrams were added, and the two records were restructured around
their findings, with a net verdict on each gen-2 change.
