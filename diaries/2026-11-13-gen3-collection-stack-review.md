# November 13, 2026 — Gen-3 collection stack review

**TL;DR:** I had Claude run a read-only bug review of the Forge branch, the
connector and `src/effects`, using Fable reviewers one at a time. It found
real engine and record problems, and I asked for a handoff to fix all of them.

I wanted to review `../forge`, `forge-connector` and `src/effects`, aimed at
bugs around gen-3 data collection rather than style. I explicitly asked for
Fable subagents because I had free extra usage. Claude came back with a plan
of 12 code reviewers, 6 test reviewers and one cross-cutting reviewer. I
changed the plan in three ways: one agent at a time, no model or training
code in scope, and the tests themselves reviewed for usefulness.

The reviewers needed to know what matters, so I let them read the
experiments, the specs and the project's `.claude` directory. I did not want
them reading git history or being steered by earlier refactoring sessions.
Claude kept `diaries/`, `docs/` and my user-level memory off limits for the
same reason. I also said test deletion candidates could skip the adversarial
verifiers; Claude said it would check each one itself before listing it.

The usage limit was hit twice during the day and the run resumed after each
reset. By the end there were 13 code reviewers, 8 test reviewers and 5
verifiers. The verifiers examined 99 claims: one was refuted (two workers
sharing a shard file), five turned out to be documented design, and the rest
were confirmed, many with narrower reach than first reported.

The most serious finding was in Forge itself. `Card.copyFrom` shares the
hidden-keyword list between a card and its copy, so a directed fork taken at
the untap step removes "doesn't untap during your next untap step" from the
live card. The live game then untaps a permanent that should stay frozen.
110 scripts carry that keyword. The second was in my own tests: six unit
tests hand fake PIDs to the process pool without patching the kill, so on
Windows they run a real `taskkill`. Until that is fixed, running that file
can kill an unrelated process.

The rest clustered in three places. Fork copies start with an empty
last-known battlefield, so dies and leaves-the-battlefield triggers do not
fire until the first stack resolution. The collector also loses or mislabels
data: `refs.targets` covers only the root ability (about 5,185 scripts have
targets on a sub-ability), hidden restrictions like "can't block this turn"
appear nowhere, and fired-trigger and mana records are written only at game
end, so every hard kill leaves games with negatives and no positives. A
rewrite's reduced life loss is also supervised as a gain, for 11 scripts.
Finally, the rule detectors' scenario declarations are shared and too loose,
so 22 scenarios ask for events a resolution record never carries.

The random seat crashes on "divided as you choose" abilities (131 scripts),
and my own quickstart command turns the seat on. The crash has no catch, so
the rest of the match is dropped. About 240 tests were named as deletion
candidates and about 20 pin a known bug as intended behaviour. There is no
gen-3 shard on disk or on the NAS, so none of this was checked against real
records.

Claude asked which findings I wanted to act on. I said I wanted all of them.
My plan is a new Fable session that coordinates the fixes, with Opus
implementers and Opus verifiers. Claude committed a handoff under
`docs/gen3-review-2026-11-13/` with the findings, 14 work packages and eight
open decisions. The `taskkill` fix goes first, and nobody should run the
sealed tests until it lands.
