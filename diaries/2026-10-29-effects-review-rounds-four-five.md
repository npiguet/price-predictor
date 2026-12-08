# October 29, 2026 — Effects review rounds four, five

**TL;DR:** I spent the day on the effects module review, merging round four and
round five into master and starting a sixth round late at night. The rounds cut
the module's size and fixed several real scoring and resume bugs.

*Reconstructed from my prompts and the day's commits; the session transcripts
are gone.*

The day opened with housekeeping. Claude had left a bunch of java processes
running, and I told it to kill them if it didn't need them. The cause turned out
to be the integration tests: on Windows the `java` on PATH is a launcher that
starts the real JVM as a child. Terminating the launcher left the worker JVM
alive, so a full suite run leaked a dozen 1 GB JVMs and starved the next run of
memory. The tests now kill the whole process tree, as the supervisors already
did.

Most of the morning went into the fourth review of the effects module, which I
then merged into master. It took the module from 30.7k to 24.9k lines. Retired
features went, bare strings became named domain concepts, copies collapsed into
shared helpers, and the docstrings were trimmed to their invariants. The commit
messages claim that outputs, manifests and training stayed unchanged. They say
this was checked by A/B corpus builds over real shards and by bit-for-bit
comparisons of training over fixture configurations. There were two perf wins as
well. Encoding abilities went from 162 s to 39 s on a 3k-source tree by
deduplicating and encoding once, and gate 1's progress margins now reuse the
validation pass instead of re-running the model.

One genuine bug fix fell out of the morning. About thirty keyword reminder texts
in the converted corpus had leaked raw Forge cost syntax such as
`ExileCtrlOrGrave<1/Artifact.Other>` and `Behold<1/Dragon>`, because the Python
mirror of Forge's keyword formatting didn't render those cost parts. They now
render as the Java does. A model trained on the old expansions would have read
different text for those lines.

The merge into master came around 11:30, and I asked for the worktree to be
cleaned up and the result pushed. Then I cleared the session and asked for a
review of the effects module again, which became round five. This one found real
correctness problems, and the afternoon was mostly fixes. Gate 2 never
recognised an attack on a planeswalker or battle, because Forge writes a card
defender as `Name (id)` and a player by name, so every attack fell through to
the defending player. Gate 1 scored a count's magnitude with an absolute value,
so damage netted negative by a heal counted as damage while training clamps it
to zero. A resume could silently drop a flag like `--lethality-copies`, or
continue after the vocabulary had been rebuilt at the same size, which remaps
token ids without changing any shape; it now compares both sides' settings and
the content hashes of the inputs. `collect-variants` had no holdout flags at
all, so a variant printing a text held out under a raised `--holdout-permille`
could reach training games' boards. The held-out coverage round also counted
games differently from build-corpus, so a text could satisfy the round and still
land on the manifest's under-five list.

The rest of round five was structural: a `HoldoutRule` value object, enums for
zone outcomes, head fields, surfaces and roles, and a training loop split into
pieces that own their own state. I merged it into master and pushed that
evening, around 21:00, with the merge title noting zero C901 warnings left.

Right after, I cleared again and asked for another review of the effects module.
Round six ran into the night, with commits through 22:45 numbered against a new
list of findings, but it was not merged that day.