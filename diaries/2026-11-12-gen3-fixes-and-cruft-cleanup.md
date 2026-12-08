# November 12, 2026 — Gen-3 fixes and cruft cleanup

**TL;DR:** Claude finished the gen-3 fixing round and brought fork fidelity
back to about 5%. Most of my own time went into cleaning cruft out of memories,
docs, experiment records and the output folders.

I started the day by telling Claude to run the gen-3 fixing round from the
handoff. It split the work into packages for subagents. One was about the
variants used in the scenario rounds. I pointed out that every variant needs
its script text stored somewhere, so the encoder can see it during training.
That was why variants were a preprocessing step in the first place. Claude
confirmed the design already did this and wrote it into the spec.

A Forge AI loop turned up in the collection (Chain of Smog copying itself back
and forth once both hands were empty). I asked whether we had introduced it.
Claude checked: it is stock Forge, and the diff against the merge base is
empty. I decided to leave the AI alone and contain the loops two ways, with a
floor so a numeric perturbation can never set a parameter to zero and with a
per-game cap on records.

The 20-minute fork fidelity audit came back worse than before the round: 57 of
208 forks differed (27%), against roughly 5% earlier. A debugging agent traced
it to copier regressions and older gaps that the newly compared fields
exposed. Successive audits went to 10.8% and then 5.4%.

I then pushed back on what the audit counts. Keyword and ability order do not
matter, but repeated keywords do for some. I also asked whether anyone even
gets priority in the untap step, since I thought the first priority was in
upkeep. Claude confirmed that none does. I asked why we record the board
there at all. The answer was that continuous records are trained and the
statics have not been re-applied yet at that boundary. I agreed to skip the
continuous records and forced resolutions at untap. I kept the `turn_action`
records as they are, since they might help the game-playing phase and I did
not want to rewrite that code later. I called that not very YAGNI, but I
accepted it. The mana-colour mismatch was a bug in the live snapshot, where
the AI's scan of abilities left the opponent as the activating player, so the
fork had been right. I told Claude to fix the last three copier gaps, make
`untapped_production` count only mana that can be activated, and then stop
auditing.

The output and models folders had become a mess, and I wanted them organised
before emptying them. I asked for a skill describing a layout of module, then
generation, then run. Claude first started by surveying the current mess, and
I interrupted: I did not want to fit it, I wanted it organised, and I was
emptying those folders anyway. I kept the draft in the working copy, approved
it, and had it committed and pushed. I chose `run.json` for the per-run
record so scripts can read and edit it, and I asked for the code's default
paths to follow the new layout. I assumed converted cards were irrelevant to
the effects model. Claude corrected me: sidecars join Forge abilities to
their text, the holdout is computed over them, and collection reads them.

The rest of the day was housekeeping across the project. I had Claude clean
its project memories, and a "clean" I typed as "clear" briefly deleted two
files, which Claude recovered byte for byte from earlier session
transcripts. I asked whether `docs/` could simply be deleted. I wanted the
upcoming review to start from scratch with no memory of earlier findings, so
the review briefs could go, and anything still worth keeping moved to specs or
experiments. Memories went from 57 files to 30, and across later sessions to
about 15.

I also changed my mind about what belongs in experiment records. Claude had
added sections about bugs found and fixed during implementation. I said those
are not data I want to keep, and that most of what else sat in the gen-3 record
was the same: defects found in an earlier version, with the data discarded
and the fix made. Claude deleted both of those sections, about 390 lines. I
then had the rule written into the feature-workflow skill so transient
defects stay out of experiment records.
