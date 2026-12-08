# December 2, 2026 — Scripts review final batches

**TL;DR:** I finished the `scripts/` review: every Python file there now
scores 10.0 in CodeScene, and I pushed it. Three small decisions I made along
the way fixed a record's script name, a chart's label colour and a shared
"rare mechanic" definition.

I started the day with the last question from the B12d batch. An experiment
record credited a regression coefficient to `label_probe.py`, but Claude
checked the scripts as they stood when the sentence was written and found that
`rarity_probe.py` fits that regression. I told it to fix the name. Claude
also noticed that the clause "conditioned on MV and total stats" does not match
the fit, which holds MV, power, toughness and eleven other terms. I had only
asked for the name, so that clause stayed.

After that, batches B13a through B13d ran one Opus agent at a time, taking the
encoder probes (the `l_`, `r`, `s_` and `c` series) up to 10.0. Claude
checked each report before ticking it and starting the next. Along the way the
refactors turned up real bugs: sentences that `l_analyze` printed without
computing them (one said a top bin held 5 cards when it held 3), a pasted
"0.9009" in `s_r8`, a pasted "c1b measured +0.14" in c9, and c4's hand-written
test cards saying "CARDNAME deals" where the converter writes "it deals".
Under my rule that bugs found while refactoring get fixed, each got its own
commit.

B14, the gen-2 effect charts, stopped at its first step. The agent redrew all
44 committed charts with unchanged code, and `combat-keywords.png` differed.
An earlier refactor had dropped the dark-grey ink colour from two reference
labels. Giving every strip chart that colour broke five others, so it was
specific to this chart. I chose option (a), treating it as a refactor bug:
restore the colour in its own commit, so the code reproduces every committed
chart and the pixel check stays meaningful. After that all 44 were
byte-identical after every commit.

The one open question from B13c was that `s_r17` and `s_r17b` meant different
things by "rare mechanic". One counted type and cost-shape flags and the other
counted only keywords and phrases. I went with Claude's recommendation of
keywords and phrases only, since a rare card type or hybrid cost is not a
mechanic. Only `s_r17` changed, dropping seven classes.

A last scoring pass over all 294 files found one straggler, `p0_build.py` at
9.68, which Claude fixed. I then asked for the branch to be merged and pushed.
I was already on `master`, so it was a fast-forward of 49 commits. The full
test run passed on the pushed commit.
