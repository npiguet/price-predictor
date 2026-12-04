# October 13, 2026 — Gen-2 first arm, input bugs

**TL;DR:** The gen-2 corpus finally built, and the first sweep arm (64-dim) ran
after two OOM crashes and trained to an early stop. The probe results exposed
input-wiring bugs, so I decided to fix them and retrain that arm.

The corpus build was killed by Claude Code's memory-pressure reaper around
01:10, in the write pass. I started the driver myself in PowerShell this time,
with 8 workers, so the reaper couldn't touch it. It got through the large
held-out-coverage shards at 25 GB private memory and finished at 04:59. I had
asked whether there was a leak; Claude's answer was a high-water-mark effect,
since the biggest shards come last. Gen-2 came out at 892k training records
against gen-1's 782k, with refusals close to gen-1's.

Arm 1 then crashed twice with CUDA out-of-memory errors. The first fix, batch
16 with gradient accumulation, only delayed the crash to shard 49. I had
watched memory in Task Manager climb and drop with each trough a bit higher,
and said it looked like a leak. Claude replayed the run with per-step logging
and showed that memory at the start of each step was flat. The real cause was
padding. Every step encodes 100 to 300 ability texts padded to the longest,
and gen-2 encodes whole chains up to 512 tokens, so one long chain padded
everything. Sorting each step's texts by length and encoding them in groups of
32 cut the peak from 6.4 GB to 2.9 GB at the full batch of 32. I did not
follow the explanation at first, because I thought a long ability would still
blow up the batch. It took a second round to pin down that "step" and "batch"
mean the trainer's own, and that the saving comes from storing less padding,
not from holding fewer things at once.

Training ran from 09:10 to 20:09 and early-stopped at epoch 20, keeping epoch
15 (card-disjoint 3.93, game-disjoint 3.18, gate F1 0.827). Against gen-1 at
the same epoch it trails, mostly on text-driven fields like keywords gained,
and poison swings wildly. I asked whether gen-2's target was simply harder or
whether the loss weights had changed. No reweighting, and about half a point of
the gap is just the extra heads in the total; on field terms alone gen-2 is
0.1 to 0.2 behind, and `pt_duration` is effectively a new target. I also said
that 64 dimensions for an ability vector feels short, and that the 128 and 256
arms would show it.

Two gen-3 ideas went into the draft record. One is a more dynamic curriculum,
drawing more records for weak fields from the whole corpus, with pools or an
index, possibly a database. The other is indexing the Comprehensive Rules
rule by rule, with detectors and examples that work as unit tests for rules.

The probe results sent me back to the inputs. Asking whether the model exposes
combat sub-phases led Claude to find that five combat phase names in Forge's
records don't match the model's phase list, so 35% of records landed in an
"other" slot. An audit of the other inputs found the same thing for counter
types (58% of counters) and for protection-from-colour and landwalk. The
first-strike score of 31.5% turned out to be mostly a flaw in the gate-2 check,
which ignored which damage step a record covers. I dropped the win-rate probes
entirely, since I'm not interested in them.

On numbers, Claude proposed thermometer codes. I questioned whether they suit a
transformer, since transformers can't count. The answer was that the counting
happens before the model, and attention can then compare damage and toughness
with one dot product. I wanted it in gen-2 rather than gen-3: it changes the
encoder, which hasn't been used for anything yet, and needs no new collection.
I chose thermometer codes on the board side plus "at least k" targets in the
value head, yes to fixing the gate-2 first-strike check, the probe label cap
and the affordability sweep, and to keep patience at 5. Late in the evening I
added that the codes should be capped at 40, not 20, since life often goes
above the starting 20. The fixes are versioned in each checkpoint, so gen-1
and the first `e64` keep loading as they were. `e64` will be retrained, about
eleven hours.
