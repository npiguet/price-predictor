# December 6, 2026 — Glossary rename coordination

**TL;DR:** I spent the session steering the glossary rename plan through
subagents, answering decision questions and tightening glossary entries. It
ended with a glossary reconciliation, a history rewrite to push `master`, and a
test-flakiness investigation started.

I started by handing Claude the role of coordinator for the rename plan, with
one subagent at a time and checks after each. Most of my own input was answering
questions the plan did not settle. On card colors, I pointed out that color is
per face, not per card, so a melded card does not change the front face's color.
When Claude found a handful of cards whose colors come from an ability rather
than a `Colors:` line, I asked whether they had devoid. They did not, since
Ghostfire predates it. I then chose the more robust fix: write a `colors:` line
only where it differs from what the mana cost gives.

The sealed-legal rule took the most back and forth. The Python side was wrong,
and I said so: play boosters are legitimate for drafting, while set, collector
and aftermath boosters are not. When Claude talked about a "list" of sets, I
said we only have rules, and that a fresh MTGJSON dump could be downloaded. I
liked having the rule in one place on the Java side, with the Java worker
drawing the random set. When Claude asked about consolidating the multiple
readers of the converted card format, I deferred that to a later refactoring.
For the one digital set that stays sealed-legal, I decided to leave it: it is
reprints only, so it has none of the Alchemy cards I wanted to avoid.

On process, I told Claude to keep refusing old checkpoints everywhere. I also
told it to stop running the full test suites after every task, keeping full runs
for the end of a phase and using targeted runs per task. Then I said I would be
away for about ten hours and it should go as far as it could.

A good part of the day was glossary wording. I asked for "policy" and "policy
loss" to be defined, with the difference from training loss highlighted. Then I
said Claude's first definition was longer and more verbose than a definition
needs. The shorter version was clearer, so I had that rule moved into the
`domain-modeling` skill rather than a memory note, and later had the example
removed. On heads versus labels, I asked whether a head can have several
outputs, and then whether the definition could be generic enough for the parent
glossary. It could, so "Head" went to the root and "Label head" stayed in
sealed. I corrected "seat" in the draft context: the MTG term for the eight
drafters is a pod. For the stored formats, I decided to rename them now, because
I would delete and re-collect the datasets after the many bug fixes anyway.

The "reference" definition needed the most pushing. I did not understand why a
model would be penalised for straying from its starting checkpoint. Claude
explained the RLHF-style recipe, and the penalty keeps the policy where the deck
scorer, itself a learned model, can be trusted. I asked for the resume detail to
be dropped and for the definition to say the reference is meant to be an
imitation-trained model, since I needed that clue. That became one root entry,
"Reference model".

Late in the evening a push of `master` was refused because an agent had
committed a 602 MB backup of the old MTGJSON dump under `resources/`. I told
Claude to rewrite the unpushed commits, since nothing under `resources/` should
be committed anyway, and to delete the backup branch once everything was
pushed. I later asked for an exception in `.gitignore` for the card scripting
reference, pushed `master`, and asked for the parallel-only failures in the
worker-recycle test to be investigated.
