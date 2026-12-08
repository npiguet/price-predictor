# November 9, 2026 — Fork copies, audit, restart

**TL;DR:** Over the weekend the depleted collection reached about 99,000 games
and the held-out coverage run finished. On Monday I stopped the full-strength
run, and an audit of the fork copies convinced me to restart collection.

The depleted run was the long background job of the weekend. I asked how many
games it needed and got the plan's figure of about 100,000, and I stopped it
at about 99,000 because that was close enough to move on. When the first corpus
build's freeze was refused for lack of card-disjoint games, I asked for a
lenient version just to see which rules were short. 17 of the 33 directed rules
had no record at all. I guessed that either the Forge deck picker never
includes their cards or the Forge AI never plays them. Claude checked the
second guess: carriers of nearly every mechanic got played at about the usual
37% rate. The first guess held for a few mechanics, such as aura swap and
transfigure, which appeared in one to three decks.

I also questioned a number. The log said 3,476 matches, and I expected closer
to 18k games rather than the 24k Claude had quoted. The difference is that
random-seat matches write no sealed row, so my count was the smaller one. I
didn't need the exact figure, so I told Claude to skip the recount.

The held-out coverage run covered 594 of 1,229 texts. Claude then found that
interventions only forced cards in hand, so permanents' activated abilities
were never forced, and fixed that. It also corrected its own reading: 485 of
the units in that run weren't held-out texts at all, so the run had gone better
than its report said.

Monday morning I stopped the full-strength run so Claude could fix the few
problems it had found. The big one was that Forge's position evaluator
simulates combat using the live game's random stream, so the score check that
guards each fork was random and was also changing which game got played. After
that, I asked what it meant for the data already collected. I said I didn't
know what "that score thing" was, and that my real question was whether the
records teach the model the correct consequences. Claude's answer was that
live-game records were untouched and kept fork records were self-consistent,
with one narrow exception. I said to build an audit before any more
multi-day collections.

The audit compares every fork's copy against the real game's board description
before anything is changed. The first run found about 28% of forks differing
from the real game, even though the score check had passed them. Most of it
was turn history after combat. Fixes brought it to about 5% on the third run,
mostly in damage-step probes where temporary pumps were missing. With that
number in front of me, and since the depleted corpus also predates several fork
fixes from the same morning, I decided that restarting collection from scratch
was more prudent. I didn't want to build everything else on bad data and
discover it later.

I then asked Claude to give the review subagents bug-hunting instructions and
to use the gaps found in earlier gen-2 and gen-3 collections as hints, and I
pointed it at earlier session transcripts for that. Four slices of the
connector were reviewed and each finding was checked by a second agent trying
to disprove it. 33 findings survived. Forge's hooks and copier got the same
treatment afterwards. Among the results, the copy forgets which creatures
already dealt first-strike damage, and replacement records read their board
after the replacement has run.

I stopped Claude using the built-in question pop-up, because I wanted to
discuss decisions before answering them. On mana, I said I don't want
"casting a spell taps these lands" as a link. It's enough that tapping a source
that says add {G} produces {G}, and that a paid cost says {G} was paid. That
went on the fix list. On records where the opponent responds, I suggested
dropping them, since counters and triggers write their own records, and I
accepted that we would lose fizzles. I also pushed that a record should read
the board for the cost part at casting and for the effect part at resolution.

I made a rules claim that Claude disputed. I said a card moves from hand to
graveyard when cast. Claude quoted rule 601.2a, that the card itself moves to
the stack, and I said I agreed with the correction. The corrected record
moments went into the gen-3 spec and experiment files. Late in the day I asked
Claude for a handoff file because the context was running out, and I cleared
the session.
