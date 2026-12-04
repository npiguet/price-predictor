# October 8, 2026 — Gen-2 stage 0 and noise pilots

**TL;DR:** I finished verifying the gen-2 effect model, then ran stage 0 on
gen-1: knowledge probes plus three noise pilots that picked r = 0.1. The probes
also exposed a collector bug that drops every death from damage.

The day started with fallout from the usage limit. Claude told me it had used
Fable for two subagents, and the Java collector one was cut off mid-work. The
rule is now Opus only, and a fresh Opus agent finished the collector and
random-seat work. Claude Code then crashed, and the crash cost me the first
attempt at the gen-1 regression evaluation. Claude had said the evaluation was
running when the process was already gone, and I noticed because I saw 0% CPU.
I asked that every Python script from now on be started unbuffered with enough
progress logging to show something is happening. Claude added stage-level logs
to the evaluation and I saved the rule to memory.

The evaluation turned out to be slow because gate 2 parsed the entire raw
corpus. A cheap pre-filter on the shard lines took it from hours to 11 minutes,
and it scored exactly 1,074 observations, the same total as the 18 September
report, so nothing was dropped. Gen-1's verdicts came out unchanged under the
gen-2 code, after a tokenizer fix so the old checkpoint is read with the rules
it trained under.

Profiling the new trainer showed 3.4 steps/s against 6.4 for the old one.
Per-step host syncs, an unprefetched batch and an extra masked MLM encoder pass
were the causes. While the pilots ran I noticed CPU and GPU ping-ponging, and
Claude confirmed GPU utilisation swinging between 2% and 83%. I asked for the
pilots to be restarted on the sync fixes, and Claude agreed that two processes
at once would overflow the 8 GB card, so I did not pursue running two. I had
Claude build batch prefetch in a separate worktree, to be merged after the
pilots. Then pilot 0.05 died with a CUDA out-of-memory at the start of epoch 3,
because the MLM pass built its memory while the first pass was still held for
backward. Since all three pilots shared seed 7 they would have hit the same
crash, so Claude moved the MLM pass after the backward step, merged prefetch
early and restarted everything. I also had Claude add orjson, though it only
bought about 1.4x on decoding because building the dataclasses dominates.

The pilots could not be separated on validation loss: card-disjoint at epoch 3
was 4.57, 4.51 and 4.46 for r = 0.05, 0.1 and 0.2, about a 2% spread on a
single seed. The value head got steadily worse as noise rose. I agreed to run
the gate-3 geometry check on each pilot's ability cache instead. That did
separate them. At 0.1 the top principal component took 25.7% of variance with
a participation ratio of 7.07, while 0.2 broke the 30% collapse limit. Gen-1
had 40.0% and 3.93. So the sweep arms use r = 0.1.

The gen-1 knowledge probes ran in 17 minutes on 0.58 GiB of GPU memory. The
embedding says what kind of ability a line is but holds few of its amounts. The
model's own trigger-fires read-out sits near chance even though its trunk
encodes it, because gen-1 never trained that head.

Two results looked wrong, so late in the day I asked whether they were settled.
Claude admitted they were not and that it had passed on the probe agent's
explanation of the death problem without checking it. I told it to figure them
out before starting gen-2 collection. The raw shards showed 515 lethal-looking
damage events in 12 shards and none with the death in the same record. Both
collector paths write a resolution's effect half before Forge runs
state-based actions, so burn and -X/-X deaths are discarded. That is why gen-1
learned that damage kills nothing, and it has to be fixed before collection.
The inverted legality score was a probe read-out bug, since that field only
trains on legal targets. The 0.90 affordability score was a chance alignment
in an untrained head. Claude proposed fixing the probe and taking the deaths
fix through the spec workflow first.
