# October 28, 2026 — Effects review and pruning

**TL;DR:** I asked for a review of the effects module and pushed on its size.
The fixes and a round of dead-code and feature removal landed by evening.

*Reconstructed from my prompts and the day's commits; the session transcripts
are gone.*

I started the evening around eight by running `/review` on the effects Python
module. After a quick look at settings and usage, I went back to a second
session and told it to continue. What I wanted to stress was the size: the
module seemed pretty large, and I know it does a lot of things, but 30k lines
of code seemed excessive to me.

By late evening the review had turned into commits. The first one fixed a
handful of latent bugs. Sidecar lookups that swallowed a missing key now tally
it instead. A card with no sidecar is skipped and counted rather than crashing
the loader. The collectors notice an explicit `--effect-records` even when it
spells the default path. A misspelt baseline name for `--variant-checkpoint`
is rejected at parse time, where before it read as gate 1's skip. Validation
now sums the objective that actually ships rather than the backward total.

The second commit was the size answer. It removed about 3,700 lines and four
retired features: the token-key remap, which gen-2 never used and no check
depended on, the Python mirrors of Forge's API lists, the scorer smoke test,
which was informational and gated nothing, and the raw-shard fallback in
evaluation. Evaluate now refuses a checkpoint that records no curated corpus.
I kept the manifest fields for the removed remap, written empty, so every
pinned digest stays unchanged. The completeness guard for Forge's API table
moved into a Java test, which is where a misspelt key would actually match
nothing. A third commit brought the effect-model specs in line with what had
been retired.
