# November 20, 2026 — Coordinating gen-3 review fixes

**TL;DR:** A day of driving the gen-3 review fixes through Claude sessions and
subagents, with few decisions of my own. The ones that mattered: required paths
in the draft and sealed CLIs, and questioning why QB tasks were being skipped.

Most of the day was resuming handoffs. The overnight restart had cut off a
session mid-task, so I asked Claude to work out where it had stopped. It found
K04a's edits sitting uncommitted in the tree, checked the diff against the
brief, and carried on from there.

Late the night before, once the L06c subagent reported, I told Claude to make
the draft and sealed CLI defaults required too. Every flag that defaulted to a
path under `output/` or `models/` now has to be passed explicitly. Claude
split that into a draft task and a sealed task and queued them behind K03,
since both touch the same sealed CLI file.

Around mid-morning I stopped one subagent (L04) partway through its work and
then resumed it. After that I told Claude to update the handoff, give me a
resume prompt and stop before code-health block B, because I wanted to start
that block from a new session.

In the afternoon I noticed that many of the QB tasks looked skipped and asked
about it. Claude admitted it had been sending the M refactors first, because
several rewrite files that a QB task names, and refactoring those files twice
would be wasted work. It had not told me it was leaving file order. I said that
made sense. The new rule is that the single Opus slot alternates between the M11
chain and the free Opus QB tasks, with Sonnet taking free QB tasks in order.

Two questions stayed open at the end: whether to delete `generated_script` from
`keyword-definitions.json`, which Claude recommended, and whether to keep the
capabilities the spec names but no rule uses, which Claude also recommended. The
full Python unit suite passed before the next tasks were dispatched. The session
was getting large, so I asked for another handoff and a fresh-session prompt.
