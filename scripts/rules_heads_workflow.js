export const meta = {
  name: 'rules-heads',
  description: 'Re-judge every mechanical and legality rule against the gen-3 model: the output trained on it and the inputs it needs, then verify',
  phases: [
    { title: 'Map', detail: 'one Sonnet agent per packet writes rules/heads/<unit>.jsonl', model: 'sonnet' },
    { title: 'Verify', detail: 'Opus re-checks each packet against MODEL-FIELDS.md and fixes in place', model: 'opus' },
  ],
}

// The checkout the agents work in; pass args.root to run against a worktree.
// args.packets: an array of unit lists, one per map agent (rules/packets.json's units).
const WT = args.root || 'C:/Users/nicol/IdeaProjects/price-predictor'
const VERIFY_MODEL = args.verifyModel || 'opus'

function limiter(n) {
  let active = 0
  const q = []
  const next = () => {
    if (active >= n || !q.length) return
    active++
    const { fn, res, rej } = q.shift()
    fn().then(res, rej).finally(() => { active--; next() })
  }
  return fn => new Promise((res, rej) => { q.push({ fn, res, rej }); next() })
}
const slot = limiter(4)
// One Opus agent at a time: the operator's budget allows no more.
const opusSlot = limiter(1)
const run = (prompt, opts) => {
  const go = () => agent(prompt, opts)
  return slot(() => (opts.model === 'opus' ? opusSlot(go) : go()))
}

const COMMON = `Working directory: ${WT} (a checkout). All paths are relative to it. Do not cd elsewhere, do not write outside rules/heads/, do not commit. Run Python as .venv/Scripts/python.exe, never a bare python.`

const SCHEMA_TEXT = `
## The question

For each rule, decide whether the gen-3 effect model, as the code builds it today, can LEARN it: whether it READS every fact that decides the rule's outcome, and whether some output is TRAINED on that outcome by the records build-corpus keeps. The rule's scenarios (rules/scenarios/<unit>.json) make this concrete: the difference in "expected" between a scenario's fires and does_not_fire variants is the outcome that must be trained, and each variant's "delta" is a fact the model must read. rules/MODEL-FIELDS.md is the authority on what the gen-3 model reads, what it is trained on, and which gen-3 plan items were built; read it first and in full. When it leaves a doubt, the code is src/effects/domain/surface_builder.py and the modules it imports (record -> inputs) and src/effects/domain/effect_targets.py with the target modules it imports (record -> targets).

The existing heads line for each rule judged the GEN-2 model. Much that gen-2 lacked, gen-3 now reads or predicts (every line of a permanent, subtypes, owner, designations, chosen values, relations such as attached-to, attacks, blocks and targets, the resolution outcome, the timing and failed-check columns, and more: MODEL-FIELDS.md says exactly which). Re-judge every line from scratch against MODEL-FIELDS.md; never keep a verdict, an output or a missing input only because the old line had it.

Judge where the outcome actually lands as records carry it today. Examples:
- A creature dying in the state-based check after a burn spell resolves: the spell's effect half holds the death, so zone_outcome (died) is trained.
- A replacement such as "if it would die, exile it instead": the destroy spell's effect half carries the zone change to exile, so zone_outcome is trained; the rewrite record's replacement_result trains what the replacement did.
- A static ability on a permanent other than the acting one (an anthem, "creatures can't block"): gen-3 reads every line of every permanent, so check MODEL-FIELDS.md for the line and its flags rather than calling the input missing.
- A rule whose outcome only a turn_action record shows (a creature that does not untap, a skipped draw): turn_action records are kept out of every corpus stratum, so the verdict is "recorded"; gen3-fields refuses any other verdict for such a rule.
- A rule whose only outcome is the game's end (a player losing or winning): game-ending records are not curated (decision D13), so output "recorded" with "record:event:player_removed" and "new:game_result", and the note exactly "game-ending records are not curated (D13)."
- An output that exists but is not supervised on the record class that shows the outcome (MODEL-FIELDS.md says which records supervise each field) is not "trained" for that rule.

## Output format: rules/heads/<unit>.jsonl

One JSON object per line, one line for EVERY rule of the unit whose triage category is mechanical or legality and whose observability is not none (rules/triage/<unit>.jsonl), in rule order, and for no other rule:

{"id": "704.5f", "output": "trained", "outputs": ["zone_outcome"], "input": "complete", "inputs_missing": [], "note": "", "gen3_inputs": [...], "gen3_outputs": [...], "gen3_fixes": [...], "gen3_dropped": [...], "learnable_after_gen3": true}

- The five gen3_* keys and learnable_after_gen3: copy them from the existing line unchanged. A later command (gen3-fields) recomputes them from your verdict; validation fails on a line without them.
- "output", exactly one of:
  - "trained": an existing output of the gen-3 model, named in MODEL-FIELDS.md, is trained on this outcome by the records build-corpus keeps.
  - "recorded": a record carries the outcome, but no output is trained on it.
  - "missing": no record carries the outcome at all.
  - "planned": do not use; nothing is planned beyond gen-3 for this pass.
- "outputs": non-empty list. Existing output names exactly as MODEL-FIELDS.md spells them (the validator accepts only the model's own names, plus the counters_delta_<type> and mana_delta_<colour> families). For "recorded", name what the record carries as "record:<field or event:type>" and the "new:<output>" that would train it. For "missing", name "new:<output>". A "trained" rule may also list a "new:" output when the existing one captures the outcome only partly; say why in note.
- "input": "complete" when the model reads every fact that decides the outcome (every variant's delta), otherwise "incomplete".
- "inputs_missing": empty when complete; otherwise tagged names: "snapshot:<field>" (in the record's snapshot, not read by the model) or "new:<name>" (not recorded at all). Never list a fact MODEL-FIELDS.md says the gen-3 model reads.
- "note": one short sentence when a judgement was borderline or a fact is read only partly, else "".

Names: a missing input or output that the old line named, or that rules/gen3-fields.json lists among its "dropped" names, keeps that name when the reason still applies, so the counts stay comparable (for example "new:game_result", "new:subgame_boundary", "new:band_membership"). Otherwise invent a short snake_case name that says what is missing.
`

const MAP_SCHEMA = {
  type: 'object',
  properties: {
    units: { type: 'array', items: { type: 'object', properties: { unit: { type: 'string' }, lines: { type: 'integer' }, changed: { type: 'integer', description: 'lines whose verdict, outputs or missing inputs changed' } }, required: ['unit', 'lines', 'changed'] } },
    heads_errors: { type: 'integer', description: 'heads-line errors the validate command reports at the end' },
  },
  required: ['units', 'heads_errors'],
}
const VERIFY_SCHEMA = {
  type: 'object',
  properties: {
    changed: { type: 'integer', description: 'heads lines changed' },
    fixes: { type: 'string', description: 'at most three sentences: what kinds of mistakes were fixed, with one example rule id each' },
    heads_errors: { type: 'integer' },
  },
  required: ['changed', 'fixes', 'heads_errors'],
}

const validateCmd = units => `.venv/Scripts/python.exe scripts/rules_catalogue.py validate ${units.join(' ')} --no-cards --heads`

const VALIDATE_SCOPE = `Only the errors about heads lines are yours: those naming a rule id with "heads line", "output", "outputs", "input", "inputs_missing" or "gen3". The validator also reports scenario errors (such as "no detector"); they are known, outside this pass, and never a reason to edit anything outside rules/heads/.`

const mapPrompt = units => `${COMMON}

Units: ${units.join(', ')}.
${SCHEMA_TEXT}
## Steps

1. Read rules/MODEL-FIELDS.md in full.
2. For each unit: read rules/triage/<unit>.jsonl, rules/scenarios/<unit>.json and the existing rules/heads/<unit>.jsonl; read rules/cr/<unit>.md for a rule's text when the triage outcome and scenarios do not settle it. A rule listed under the scenario file's "skipped" still gets a heads line, judged from its text and triage outcome.
3. Rewrite rules/heads/<unit>.jsonl for each unit with every line re-judged against the gen-3 model.
4. Run: ${validateCmd(units)}
   ${VALIDATE_SCOPE} Fix every heads error and re-run until none is left. Report the final count of heads errors.`

const verifyPrompt = units => `${COMMON}

Units: ${units.join(', ')}.

Another agent rewrote rules/heads/<unit>.jsonl for these units, re-judging each rule against the gen-3 model. Check every line independently, as a skeptical reviewer, and fix what is wrong in place. The usual mistakes: a missing input listed that gen-3 now reads (every line of a permanent, subtypes, owner, designations, a relation such as attached-to or blocks); a fact still not read that the line calls complete (MODEL-FIELDS.md lists what is in the snapshot and not read, and what no record holds); calling an outcome "trained" when its output is not supervised on the record class that shows it, or when build-corpus refuses those records (game-ending records, turn_action records); naming an output that does not exist or misspelling one; a turn_action-only rule not marked "recorded"; a game-end-only rule without its D13 note.
${SCHEMA_TEXT}
## Steps

1. Read rules/MODEL-FIELDS.md in full, then for each unit rules/triage/<unit>.jsonl, rules/scenarios/<unit>.json and rules/heads/<unit>.jsonl; the rule text in rules/cr/<unit>.md where needed; the source files named above where MODEL-FIELDS.md leaves a doubt.
2. Correct each wrong line in place. Leave correct lines byte-identical.
3. Run: ${validateCmd(units)}
   ${VALIDATE_SCOPE} Fix until no heads error is left.`

const short = units => units.length > 3 ? `${units[0]}..${units[units.length - 1]}` : units.join(',')

const results = await pipeline(
  args.packets,
  units => run(mapPrompt(units), { label: `map:${short(units)}`, phase: 'Map', model: 'sonnet', effort: 'medium', schema: MAP_SCHEMA }),
  (m, units) => m && run(verifyPrompt(units), { label: `verify:${short(units)}`, phase: 'Verify', model: VERIFY_MODEL, effort: 'medium', schema: VERIFY_SCHEMA })
    .then(v => ({ units, map: m, verify: v })),
)
return results
