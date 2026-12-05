# Research: Draft Agent — Online Self-Play GRPO Trainer (Generation 3)

**Feature**: 021-draft-online-grpo | **Date**: 2026-08-05
**Inputs**: [spec.md](spec.md); normative source
[`specs/2026-08-04-draft-agent-gen3-online-grpo.md`](../2026-08-04-draft-agent-gen3-online-grpo.md);
rationale
[`experiments/2026-06-15-draft-agent-gen3-online-grpo-design.md`](../../experiments/2026-06-15-draft-agent-gen3-online-grpo-design.md)
and [`experiments/2026-06-10-draft-agent-gen2-design.md`](../../experiments/2026-06-10-draft-agent-gen2-design.md).

The feature is **one new application use case** (`train-draft-agent-online`) that
fuses two existing halves that today live in separate processes: the live-play
draft-data supervisor (Forge worker + pick side-channel + deck labeling) and a
draft-agent trainer (state walk + batched policy forward + AdamW loop). The new
code is the round loop that alternates them in one process, the single-term GRPO
update, and the four-axis diagnostics. Everything else is reuse or a small,
named extension.

## Codebase Survey

### Overlapping domain vocabulary

| Existing concept | File / symbol | Decision |
|---|---|---|
| Two-headed agent (policy + critic) | `draft/domain/draft_agent_model.py` — `DraftAgentModel`, `DraftAgentConfig` | **Reuse unchanged.** The learner is the same model; only the policy head is trained. The critic head is carried through untouched (spec FR-027). |
| Typed-token per-pick state | `draft/domain/draft_state.py`, `draft/domain/draft_geometry.py`, `draft/application/draft_pick_states.py` — `iter_seat_pick_states` | **Reuse unchanged.** Every training state is the same `(seat, pack, pick)` state the gen-1 imitation loader and the gen-2 RL loader build (spec FR-007). |
| Online (request-stream) state reconstruction | `draft/domain/online_draft_state.py` — `OnlineDraftStateTracker` | **Reuse unchanged.** Used at *pick* time inside the pick service; the trainer separately rebuilds states from the finished record (D6). |
| Live policy inference for one label | `draft/application/agent_pick_service.py` — `AgentPickService` | **Extend (additive constructor).** Add `AgentPickService.from_model(...)` so a service can wrap an already-constructed `DraftAgentModel` instead of loading a checkpoint path — the mechanism by which the learner label is piloted by the live in-training policy (D3, spec FR-012). Existing path-based construction unchanged. |
| Label → service registry + label validation | `draft/application/agent_registry.py` — `AgentRegistry`, `FORGE_BUILTINS`, `parse_agent_checkpoints` | **Extend (additive kwarg).** Add an optional `preloaded: dict[str, AgentPickService]` to `AgentRegistry.build` so the learner's live-model service joins the frozen path-loaded ones and counts as a bound label during validation (D4). `parse_agent_checkpoints` is reused verbatim for `--learner` / `--frozen` `NAME=PATH` parsing. |
| Agent-mix categorical | `draft/application/agent_mix.py` — `parse_agent_mix`, `format_agent_mix` | **Reuse unchanged** for `--mix`. |
| Draft-data supervisor (worker lifetime, pick routing, record assembly, fault counting) | `draft/application/generate_draft_data.py` — `GenerateDraftDataSupervisor`, `assemble_record`, `build_labeler` | **Extract + reuse.** The worker-driving body of `_supervise` becomes a public `iter_records()` generator that yields assembled `DraftRecord`s forever and restarts a crashed worker; `run()` is rewritten as its consumer (counting, appending, progress, target). The online loop holds the same generator **suspended** between rounds — that suspension *is* the resident worker (D1, spec FR-005). No parallel supervisor is introduced. |
| Pod-relative leave-one-out reward | `train_draft_agent._leave_one_out_rewards` **and** `train_draft_agent_rl._leave_one_out_rewards` (already duplicated) | **Extract to a shared module** (third-instance rule; see below). Same formula and failed-build handling the gen-3 reward needs (spec FR-008). |
| Length-bucketed batching | `train_draft_agent.length_bucketed_batches` **and** `train_draft_agent_rl.length_bucketed_batches` (already duplicated) | **Extract to the same shared module.** Reused verbatim for the round's one pass. |
| Masked policy distribution helpers | `train_picker._masked_log_softmax/_policy_entropy/_kl_penalty`, `train_draft_agent_rl._masked_log_softmax/_policy_entropy/_kl_divergence`, `train_draft_agent._masked_log_softmax` | **Extract to a shared torch module** (third-instance rule). The gen-3 loss and the exploration/movement diagnostics need exactly these, with the same `0·-inf` NaN-gradient guards. |
| LR scaffolding (warmup-then-constant, per-group clip, plateau controller) | `train_draft_agent._make_scheduler`, `_PlateauLR`, `_reapply_resume_lr`, `_select_device`; `train_picker._clip_per_group`, `train_scorer._clip_per_group` | **Import (as gen-2 already does)** for the scheduler/device helpers; **extract** `clip_per_group` (already duplicated twice, inlined twice more). Gen-3 uses warmup-then-constant with **no** plateau annealing (spec FR-026 forbids a held-out-loss guard, which is what drives the plateau counter). |
| Checkpoint persistence + RL metadata | `draft/infrastructure/draft_agent_store.py` — `DraftAgentStore`, `LoadedDraftAgentCheckpoint.rl_metadata` | **Reuse unchanged.** `rl_metadata` is already a free-form dict; gen-3 writes `algorithm="online-grpo"` plus its own hyper-parameters (spec FR-027). No store change needed. |
| Corpus IO | `draft/infrastructure/draft_record_io.py` — `append_record`, `read_records` | **Reuse unchanged.** One append-mode handle held open for the run (spec FR-020). |
| Per-agent deck-score summary | `draft/application/analyze_generated_decks.py` — `deck_score_summary` | **Reuse (post-hoc read + yardstick).** The *live* anchor margin is computed in-loop from `deck_score`s already in hand; the same figure is recomputable from the corpus with this command (spec FR-020, US3). |
| Forge worker launcher | `draft/infrastructure/draft_worker_connector.py` — `DraftWorkerConnector.start` | **Extend (one optional kwarg).** Forward the new `-Ddraft.required.agent` system property (D2). |
| Java draft worker | `forge-connector/.../DraftWorkerMain.java` — per-drafter `mix.sample(random)` | **Extend (~6 lines).** Honour `-Ddraft.required.agent`: after sampling the pod's agents, if none carries the required label, overwrite one uniformly-chosen seat with it (spec FR-003's "force one seat to the learner"). |

No parallel domain concept is introduced and no rename is needed: gen-3 reuses
`DraftRecord`/`Drafter`/`Booster`, the typed-token state, the mix-label vocabulary,
and the checkpoint format as-is.

### Adjacent prior art

| Sub-problem | Existing solution | Decision |
|---|---|---|
| Driving Forge for drafts, restarting a crashed worker | `GenerateDraftDataSupervisor._supervise` | **Reuse via extraction** (D1). Not reimplemented. |
| Answering live pick requests / fault handling / consecutive-fault abort | `GenerateDraftDataSupervisor._route_pick_line`, `_answer_pick`, `_register_fault`; `contracts/pick-protocol.md` (spec 019) | **Reuse unchanged.** Gen-3 inherits the "abandon the draft, never substitute" discipline and `--max-consecutive-faults`. |
| Building + scoring each drafter's pool (the reward source) | `generate_draft_data.build_labeler`, `_SearchLabeler`, `_PickerLabeler` (batched per pod) | **Reuse unchanged.** `--scorer-checkpoint` / `--build-method` / `--picker-checkpoint` / `--cards-path` mean exactly what they mean for `generate-draft-data` (spec FR-005). |
| Shared card-embedding table + per-pick collate | `train_draft_agent_rl._Loader`, `_collate`, `RLExample` | **Mirror structurally** (a smaller sibling): the gen-3 loader drops `critic_active`, `value`, GAE fields and the multi-corpus split, keeping `card_idx`-into-shared-table memoization and the length-bucketed collate. |
| `.npz` card embeddings | `sealed/infrastructure/converted_card_locator.py` — `ConvertedCardLocator.load_embedding` (memoized by name) | **Reuse unchanged.** One locator instance shared by the labeler, the pick services, and the trainer, so each card's `.npz` is decompressed once per run (D14). |
| Batched policy forward at temperature `T` over PACK positions | `agent_pick_service._select` (single pick), `train_draft_agent_rl._compute_loss` (batched) | **Reuse the batched form.** The update and the diagnostics pass are the same masked-softmax-over-`PACK`-at-`T` computation, batched. |
| Checkpoint round-trip + architecture/width fail-fast | `train_draft_agent_rl._check_dims`, `AgentRegistry.build` geometry checks | **Reuse.** Same messages/behaviour for the learner's starting checkpoint (spec FR-024). |
| CLI subparser + lazy import + `set_defaults(func=…)` + exit codes | `draft/infrastructure/cli.py` | **Reuse the convention** for `train-draft-agent-online`. `cli_resume.resolve_resumable_args` is **not** used — gen-3 has no `--resume` (each run is a fresh online run from `--learner`'s starting checkpoint). |

### Convention alignment

Mirror the `train-draft-agent-rl` sibling (spec 020) exactly:

- New use case at `src/draft/application/train_draft_agent_online.py`; CLI
  subparser `train-draft-agent-online` in `src/draft/infrastructure/cli.py`
  (lazy application import inside `run_*`).
- Pure/near-pure helpers get one fast unit-test file each under
  `tests/unit/draft/`; the end-to-end path gets one integration smoke test under
  `tests/integration/` with a fake worker (the pattern of
  `tests/unit/draft/test_supervisor_pick_routing.py` and
  `tests/integration/test_draft_supervisor_restart.py` — no JVM required).
- Checkpoints via `DraftAgentStore` to `models/draft/agent/`.
- Dependency direction unchanged: `draft` → `sealed` → `price_predictor`, never
  the reverse. The extracted torch helpers therefore land in `price_predictor`
  (the only package `sealed` may import from).
- Java changes stay inside `forge-connector`, tested by a JUnit test alongside
  `DraftWorkerMainTest.java`.

### Third-instance check

Four helpers are already duplicated in the codebase and gen-3 would be the next
copy. Per Principle VII these are **extracted now**, not copied again:

| Helper | Current copies | Extract to |
|---|---|---|
| `masked_log_softmax`, `policy_entropy`, `kl_divergence` | `train_picker` (as `_kl_penalty`), `train_draft_agent_rl`, `train_draft_agent` (log-softmax only) | `src/price_predictor/infrastructure/torch_training.py` (**new**; sits beside the existing `torch_checkpoint.py`, importable by both `sealed` and `draft`) |
| `clip_per_group` | `train_picker`, `train_scorer` (+ inlined in both draft trainers) | same module |
| `leave_one_out_rewards` | `train_draft_agent`, `train_draft_agent_rl` | `src/draft/application/draft_training_common.py` (**new**, sibling of the already-extracted `draft_pick_states.py`) |
| `length_bucketed_batches` | `train_draft_agent`, `train_draft_agent_rl` | same module |

Scope control: the extraction is mechanical (identical bodies), and the existing
call sites are updated in the same change so the codebase converges rather than
gaining a fifth copy. Existing unit tests import several of these by their
current private module names
(`tests/unit/draft/test_draft_loss.py`,
`tests/unit/draft/test_length_bucketing.py`,
`tests/unit/sealed/application/test_train_picker.py`,
`tests/unit/sealed/application/test_train_scorer.py`) — those imports are
repointed at the shared module in the same task.

**Still deferred** (unchanged standing decision from specs 017/018/020): the
whole training-loop scaffold is *not* extracted. Each trainer's
loss/metric/dataset bodies genuinely diverge, and gen-3's loop diverges the most
(no val split, no epochs, and its stopping/annealing key off an in-loop margin
rather than a held-out loss — rounds interleaved with generation).
`_make_scheduler` / `_PlateauLR` / `_select_device` continue to be imported from
`train_draft_agent`, as `train_draft_agent_rl` already does — and D16's annealing
imports that same `_PlateauLR` rather than growing a second copy, which is
precisely the reuse this deferral assumes.

## Technical decisions

### D1 — The loop: a suspended record generator owning one resident worker

**Decision**: Extract the worker-driving body of
`GenerateDraftDataSupervisor._supervise` into a public generator

```python
def iter_records(self, launch, labeler) -> Iterator[DraftRecord]
```

that launches a worker, routes pick lines, assembles each transcript into a
`DraftRecord`, yields it, and relaunches on worker exit — forever, until
shutdown. `run()` becomes its consumer (append + count + progress + target).
The online trainer creates the generator once and pulls `--drafts-per-round`
records per round, leaving it **suspended** in between; `close()` at run end
terminates the JVM via the generator's `finally`.

**Rationale**: suspension is exactly the resident-worker semantics FR-005 asks
for, with zero new process-management code. Back-pressure is automatic and safe:
because every pod has ≥1 learner drafter (D2) and the pick protocol is strictly
synchronous (spec 019 contract), the worker blocks on stdin at the first learner
pick of the *next* draft the moment we stop reading, so it can neither run ahead
nor fill the pipe. It also means no draft ever straddles a weight swap: a draft
begun after the boundary has *all* of its learner picks answered by the updated
policy.

**Alternatives rejected**: (a) spawning `generate-draft-data` per round — pays
Forge's ~20 s JVM startup every round (explicitly rejected by the spec);
(b) a second, parallel supervisor class for streaming — duplicates the
restart/fault/labeling logic that is already tested.

### D2 — Guaranteeing ≥1 learner drafter per pod: a forced seat in the Java worker

**Decision**: New JVM system property `-Ddraft.required.agent=<label>`, forwarded
by `DraftWorkerConnector.start`. After `DraftWorkerMain` samples the pod's eight
agents from the mix, if none equals the required label it overwrites one
uniformly-chosen seat with it. Absent/blank ⇒ today's behaviour exactly.

**Rationale**: this is the spec's "force one seat to the learner" (FR-003), done
where the sampling actually happens. It is ~6 lines, needs no protocol change,
and is unit-testable in `DraftWorkerMainTest`.

**Alternative rejected**: discarding learner-free transcripts on the Python side.
The pod would already have been drafted and (worse) the eight decks built and
scored before we could tell — and FR-003 requires such a pod never be played.
It would also silently distort the realised mix.

**Plumbing** (the whole chain, so no link is left dangling):
`GenerateDraftDataConfig` gains an optional `required_agent: str | None = None`;
`GenerateDraftDataSupervisor._default_launch_worker`
(`generate_draft_data.py:535`) forwards it to
`DraftWorkerConnector.start(required_agent=…)`, which adds the property only when
non-`None`; the online trainer sets it to the learner label on the config it
builds. Existing callers pass nothing and keep byte-for-byte behaviour. The Java
change alone is inert — the launch site is what arms it.

**Cost**: the fat JAR must be rebuilt (`cd forge-connector && mvn package
-DskipTests`) before the first gen-3 run; called out in quickstart.md.

### D3 — The learner drafter is piloted by the live in-training model instance

**Decision**: `AgentPickService.from_model(model, config, locator, …)` wraps an
existing `DraftAgentModel` rather than loading a checkpoint. The trainer passes
the very model it optimises, so "push the updated weights into the pick service"
(FR-012) is structurally a no-op — the service always reads current weights. The
trainer owns mode/device: `model.eval()` for the generation phase,
`model.train()` for the update phase. `from_model` does not call `.eval()`/`.to()`
itself (documented precondition), unlike the path-loading constructor which owns
a model nobody else touches.

**Rationale**: the strongest possible form of FR-012's on-policy guarantee — there
is no copy that can go stale — and it removes a per-round 50+ MB `state_dict`
clone.

**Alternative rejected**: `service.load_state_dict(model.state_dict())` each
round. Identical behaviour, extra copy, and one more way to forget the push.

### D4 — Registry composition: frozen labels from paths, learner pre-built

**Decision**: `AgentRegistry.build(frozen_paths, mix_labels, …, preloaded={learner_label: learner_service})`.
`preloaded` services are merged into the service map and treated as bound labels
for FR-003 validation; the geometry checks (`config.packs == PACKS`,
`config.P ≥ pack_size`) run over preloaded services too.

**Rationale**: keeps one place that owns "every agent name is a built-in, a frozen
agent, or the learner", instead of a second validation path in the trainer.
Avoids loading the learner checkpoint twice (once into the trainer, once into a
throwaway service).

### D5 — Per-label temperature: the learner samples, the field defaults to argmax

**Superseded the original "every model-piloted seat samples" decision on
2026-08-05.** The reasoning below replaces it; the original is preserved at the
end for the record.

**Decision**: temperature is set per label by `--agent-temp "LABEL=T,…"`, which
replaces the single global `-T` outright. A label the map omits is served in
`pick_mode="argmax"`; a label it names with `T > 0` is served in
`pick_mode="sample"` at that `T`. The map must name the learner with a positive
value — sampling is its sole exploration mechanism, and that same value is what
every policy distribution in the loss is evaluated at, which is what keeps the
update on-policy. Every **frozen** agent therefore plays argmax *by default*,
which is the behaviour this decision originally mandated outright; naming one in
the map is an opt-in experiment that trades field strength for pod diversity.
Forge built-ins cannot be named at all (their randomisation is Java-side and no
temperature applies) and doing so is a startup error.

**Why per-label rather than a global flag** (2026-08-06): the argmax default
preserves this decision's rationale exactly — an unadorned run behaves as before
— while making the field's play an explicit, inspectable part of the run config
instead of a constant baked into the trainer. Folding the learner's temperature
into the same map keeps one source of truth: there is no second flag that could
disagree with it and silently desync the rollout temperature from the loss
temperature.

**Rationale**: drafting is a zero-sum allocation of a fixed pool of cards, so an
opponent's mistake is not a private penalty — it is a **transfer**. When a
sampled frozen agent takes the wrong card, the card it should have taken stays in
the pack and flows downstream. Two things follow, and the original decision
counted only the first:

1. the frozen agent's own pool degrades, lowering its score; and
2. **its podmates, including the learner, receive cards a properly-playing agent
   would have kept.**

So sampling the frozen agents does not merely mis-scale the margin: it makes the
training environment easy in exactly the dimension drafting is about — what
wheels, and what is still there when the pack comes back. At a temperature of
`3.0` a frozen
agent sits near 35 % off-argmax, and with a mix like `gen3:3,gen1:5,…` half the
pod is a competent agent donating cards on purpose. The learner is then optimised
against a field that does not exist at evaluation time, where every agent plays
argmax (§ 7 yardstick).

**Why the original "like-for-like" argument does not hold**: it observed that an
argmax anchor puts a sampling handicap on only one side of the margin. True, but
that argument only concerns the margin's **zero point**, which round 0 measures
directly and for free (learner and anchor start from identical weights). It
bought a convenient zero at the cost of a distorted training environment — a bad
trade. Its third reason, matching `AgentRegistry.build`'s one-mode-for-all
signature, is implementation convenience and is not binding: the `preloaded`
parameter (D4) already accepts arbitrarily-configured services.

**Consequences that are now normative** (data-model § 7.1):

- The margin **no longer starts at ~0**. At round 0 the learner carries its
  sampling handicap while the anchor carries none *and* stops donating cards, so
  the margin opens clearly negative. Round 0 measures that offset exactly.
- The margin is **field-relative, and is not discounted**. Because seats compete
  for the same cards, a learner that improves also takes cards its podmates would
  have had: learner up *and* anchor down. This is the game rather than
  measurement inflation — denial is a legitimate draft strategy, and the reward
  is itself the pod-relative leave-one-out `deck_score`, so the objective pays for
  denial directly; the measurement and the optimisation target are the same
  quantity. There is consequently no smaller "standalone" figure to correct
  toward. What the margin *is* relative to is the **field**: it must be reported
  with the `--mix` that produced it, exactly as a win rate is reported against a
  stated opposition. The § 7 yardstick co-seats on the same principle.
- Margins are **not comparable across a change of field** — this change,
  `--agent-temp`, or `--mix`.

**Implementation**: no `AgentRegistry` change. The trainer constructs the frozen
services itself at the mode its `--agent-temp` entry implies (`argmax` when
absent, `sample`/`T` when present) and passes every service — the learner always
at `sample`/`T` — through `preloaded`, leaving
`agent_checkpoints` empty. Label validation and the geometry checks already cover
preloaded labels (D4).

**Superseded original (2026-08-05)**: "The learner *and* the frozen agents are
served in `pick_mode="sample"` at `--rollout-temperature`… like-for-like sampling
makes `mean(learner) − mean(anchor)` a comparison of two policies under identical
conditions… The anchor's absolute level is irrelevant — FR-021 only requires it
not to move, and it does not." The last clause is the error: the anchor's
*level* is indeed irrelevant, but its *play* is not, because its play determines
what the learner is passed.

### D6 — Training states are rebuilt from the finished record, not captured at pick time

**Decision**: After a round's records arrive, walk each learner drafter with
`iter_seat_pick_states` (the shared gen-1/gen-2 walk) to get
`(state, action_position)` per pick. The action is the card the booster geometry
records as taken — which for a model-piloted drafter *is* the policy's own choice.

**Rationale**: reuses the walk that is already pinned by the gen-1 equivalence
test, keeps zero new state-reconstruction code, and needs no plumbing from the
pick service into the trainer. The recomputed `log π` matches the sampling-time
`log π` exactly for the round's **first** minibatch — the update runs immediately
after the round with no intervening weight change, and both forwards evaluate the
same eval-mode model at the same `T`. Later minibatches within the pass see
already-stepped weights; that within-pass drift is D8's accepted trade-off and is
exactly what the KL-to-previous-round diagnostic (D9) exists to size.

**Alternative rejected**: capturing states/logits inside `AgentPickService` and
threading them out. Correct but couples a shared inference module to the
trainer, and the two PACK orderings would have to be kept aligned by hand.

### D7 — Advantage: round-standardised pod-relative leave-one-out reward

**Decision**: `R_seat = deck_score_seat − mean(deck_score of the other non-failed
seats in its pod)` (the extracted `leave_one_out_rewards`), then
`A_seat = (R_seat − mean_round) / std_round` over the round's surviving learner
seats. One scalar shared by all of that seat's picks; detached. No critic, no
GAE, no discounting (γ=1, terminal reward).

**Guards** (FR-023): fewer than two surviving learner rewards, or
`std_round < 1e-8`, ⇒ the round is a **no-op** — no optimizer step — logged as
`skipped (no signal)`. The drafts are still recorded and still feed the anchor
window.

**Rationale**: the spec's contract verbatim; the leave-one-out term is the
RLOO/group baseline (pod = group) and the standardisation is a scale-only
rescale so `--lr` means the same thing across rounds and sets.

### D8 — "One pass" = minibatch SGD over the round's learner picks

**Decision**: One epoch over the round's learner picks, shuffled and
length-bucketed at `--batch-size` (default 32) — ≈56 optimizer steps for 10
drafts at a ~50 % learner mix — then the batch is discarded. Each step: forward,
`−(A · logπ_T(a))` mean over the batch's learner picks, backward, per-group
max-norm clip, `optimizer.step()`, `scheduler.step()`.

**Rationale**: the design doc states this explicitly ("take one pass over them
(~56 minibatch steps at batch 32)"). Batch 32 is the fixed-and-forget value that
fits the 8 GB VRAM budget.

**Alternative rejected**: accumulating the whole round into a single optimizer
step. It is the purest on-policy form, but rounds cost 1–3 minutes wall-clock
(generation + 8 deck searches per draft), so a session fits a few hundred rounds
— i.e. a few hundred total gradient steps, far too few to move the policy. The
resulting mild within-pass off-policyness is what the KL-to-previous-round
diagnostic (D9) exists to surface, and `--lr` is the lever.

### D9 — All exploration + movement diagnostics from one post-update no-grad pass

**Extended 2026-08-05 by D17**, which adds a third resident model (`π_0`) to the
same sweep for the cumulative KL. The sweep remains a single batched `no_grad`
pass; the model count below reads "two" for the original scope.

**Decision**: Keep a second resident `DraftAgentModel` (`prev_model`). Before the
update, `prev_model.load_state_dict(model.state_dict())` — so `prev_model` **is**
πₖ, the policy that generated the round. After the update, run one batched
`no_grad` pass over the round's learner picks forwarding both models, and
accumulate:

| Quantity | From | Feeds |
|---|---|---|
| `H(πₖ)`, `exp(H)` | `prev_model` | exploration (FR-015) |
| off-argmax rate: `recorded action ≠ argmax(πₖ)` | `prev_model` | exploration (FR-015) |
| `mean log πₖ(a)` | `prev_model` | movement (FR-016) |
| `KL(π₀ ‖ πₖ₊₁)` | `init_model` + learner (D17) | movement (FR-016) |
| `KL(πₖ ‖ πₖ₊₁)` per pick | both | movement (FR-016) |

Gradient norm comes free from the per-group clip's return value (pre-clip),
averaged over the round's steps; the policy-loss term is averaged over the steps.

**Rationale**: πₖ is exactly the sampling policy, so entropy/perplexity and the
off-argmax rate are *exact* — not blurred across a pass whose weights are moving.
The same pass yields the post-update KL, which no pre-update measurement can.
Cost is one forward-only pass over ~1.8 k picks with two models — small next to
generation, and fully batched (Principle VIII). Both models' PACK sets come from
the same reconstructed state, so the argmax comparison is well-defined.

**Alternative rejected**: instrumenting `AgentPickService` to accumulate stats at
pick time (also exact and cheaper) — it spreads training diagnostics into a
shared inference module, and cannot produce the post-update KL.

### D10 — Anchor margin: a sliding window of per-draft, per-label deck scores

**Decision**: A `deque(maxlen=--anchor-window)` of per-draft
`{label: [deck_score, …]}` maps, appended as each record arrives. Each round the
loop prints
`margin = mean(all learner scores in window) − mean(all anchor scores in window)`
plus the raw per-label means (learner, anchor, every Forge label) and the window's
draft count. Failed builds (`deck_score is None`) are excluded from every mean.
Best margin + its round index are tracked for the final summary (FR-019).

**Rationale**: pure arithmetic over scores already in hand (FR-017 forbids
requiring a pause or a second command). A ~100-draft window over a ~30 % anchor
share gives ~240 anchor decks, so the windowed mean is precise. The same figure
is recomputable post-hoc via `analyze-generated-decks --agent <each>` (FR-020).

### D11 — Checkpointing: `latest.pt` every round, snapshots on a cadence, plus an advisory best

**Amended 2026-08-05** — see D16 for the best-checkpoint / patience / annealing
additions. The original decision below stands for `latest.pt` and the snapshot
cadence; "no guard" now means specifically *no held-out-loss guard*.


**Decision**: `DraftAgentStore.save_checkpoint` to `models/draft/agent/latest.pt`
every round and to `models/draft/agent/{timestamp}.pt` every `--snapshot-every`
rounds (and once at run end/interrupt). `epoch` carries the round index;
`best_validation_loss` is written as `inf` (no held-out metric exists — FR-026);
`critic_mean`/`critic_std` are carried through from the starting checkpoint
unchanged; `training_config` is the resolved run config; `rl_metadata` is

```python
{"generation": base_generation + 1, "base_checkpoint": str(learner_path),
 "algorithm": "online-grpo", "lr": lr, "rollout_temperature": T,
 "agent_temperatures": dict(agent_temperatures), "drafts_per_round": n}
```

`generation` is read from the starting checkpoint's `rl_metadata["generation"]`
(defaulting to 1 for a gen-1 starting checkpoint) + 1, exactly as the gen-2 trainer does.

**Rationale**: FR-026/FR-027/FR-028 verbatim; no store change is needed because
`rl_metadata` is already free-form and optional.

**Note (accepted, clarified 2026-08-05)**: the shared `latest.pt` means any tool
defaulting to it picks up the in-progress gen-3 mid-run.

### D12 — Seeding and reproducibility

**Decision**: `--seed` (default 42) seeds the torch/numpy init, the per-round
batch shuffling, and the pick-sampling RNG of every model service. Forge-side
randomness — booster contents, per-draft set choice, the Forge AI, the
`forge-r30`/`forge-r100` rolls, and the per-drafter mix draw — is **not** seeded, so
a run is reproducible only up to the rollouts it is given. This is stated in the
startup echo and in quickstart.md rather than enforced.

**Rationale**: the closest achievable analogue of the codebase's hardcoded
`RANDOM_SEED = 42` convention. Claiming full reproducibility would be false
advertising for a loop whose data comes from an unseeded JVM.

### D13 — No `--resume`; the run is defined by `--learner`'s starting checkpoint

**Decision**: gen-3 has no `--resume` and no resume-precedence flag resolution
(`cli_resume` is not used). Continuing a run means pointing `--learner` at the
last checkpoint written and starting a new run — which restarts the LR warmup
and resets the optimizer moments.

**Rationale**: Simplicity First. FR-025 requires optimiser/LR continuity *across
rounds within a run*, which is in-memory and free; it says nothing about
continuity across process restarts, and gen-3 has no per-round training state
worth persisting (no epoch counter, no best-val, no plateau position). Adding
`--resume` would mean persisting and re-validating optimizer state for a loop
that has no early-stop semantics to resume into.

### D14 — One `ConvertedCardLocator` for the whole run; per-round embedding table

**Decision**: A single `ConvertedCardLocator` instance is shared by the deck
labeler, every pick service, and the trainer's loader, so each card's `.npz` is
decompressed at most once per run (the locator memoizes by name). The per-round
example table is built only over the cards appearing in *that* round (a few
hundred rows), from locator cache hits.

Sharing is not free today: `build_labeler` constructs its own locator internally
(`generate_draft_data.py:347`), as does `GenerateDraftDataSupervisor._build_registry`
(`:527`). So `build_labeler` takes an optional `locator` parameter —
`build_labeler(config, *, locator=None)`, falling back to constructing one when
absent so existing callers are unchanged — and the online trainer passes its own
instance to the labeler and to `AgentRegistry.build(locator=…)` (which already
accepts one). Without that parameter the "one locator" claim is not achievable
and every card is decompressed twice.

**Rationale**: satisfies Principle VIII's load-once/caching item without carrying
a monotonically growing table (and its per-round re-`stack`) across a run that is
meant to run for hours.

### D15 — Warmup is expressed in optimizer steps, not a fraction

**Decision**: `--warmup-steps` (default 200) — the LR ramps linearly over the
first N optimizer steps of the run, then stays constant. The scheduler is still
`train_draft_agent._make_scheduler`'s `LambdaLR`, constructed **once** at run
start with no plateau controller, and stepped once per minibatch step for the
whole run (never rebuilt per round).

**Rationale**: the sibling trainers' `--warmup-frac` is a fraction of a *known*
total step count (epochs × steps/epoch). An online run has no total — it runs
until the operator stops it — so a fraction is undefined. Steps is the only unit
that expresses "a single warmup at the start of the run, then constant" (FR-025)
without inventing a fake horizon. At ~56 steps per 10-draft round the default is
≈3.5 rounds of ramp.

**Alternative rejected**: deriving the horizon from `--max-rounds` — it is
optional, so the warmup length would silently change with an unrelated flag.

## Performance Review (Principle VIII)

- **I/O batching & caching** — one shared memoizing `ConvertedCardLocator` for
  labeler + pick services + trainer, which requires the `build_labeler(...,
  locator=None)` parameter (D14); per-round embedding table built from cache
  hits; the corpus handle is opened once (append mode) and appended per record.
  **Addressed.**
- **GPU placement** — learner model, `prev_model`, `init_model` (D17), frozen pick-service models,
  scorer, and (when used) picker all move to CUDA when available; batches are
  collated onto the device (`_collate` pattern). **Addressed.**
- **GPU batching** — the round's pass is length-bucketed minibatches; the
  diagnostics pass is a single batched `no_grad` sweep (D9); the deck labeler
  already batches a whole pod through one picker or deck search + one scorer forward.
  Per-pick host↔device sync exists only in `AgentPickService._select` (one
  readout per pick), which is inherent to the strictly-synchronous pick protocol
  and unchanged from live-play. Round-level scalars are read once per round, not
  per step. **Addressed.**
- **Streaming & load-once** — drafts are consumed as a stream (never a
  materialised corpus); models/locator/labeler/worker are constructed once at
  startup and reused for the whole run. **Addressed.**
- No optimization beyond this checklist is proposed (Principle II); the obvious
  candidate — parallel Forge workers — is explicitly unnecessary here (drafts
  play no games; spec Assumptions).

## D16 — Best checkpoint, patience, and plateau annealing (added 2026-08-05)

**Decision**: the anchor margin selects an advisory best checkpoint
(`best_{timestamp}.pt`) and drives two opt-in run-control knobs — `--patience`
and `--lr-decay-patience`/`--lr-decay-factor`/`--min-lr` — mirroring
`train_draft_agent`'s `_PlateauLR` convention with **rounds** as the unit. One
shared stall counter (rounds since the last new best) feeds both; a decay resets
it, so an armed patience can only fire at `--min-lr`.

**Rationale**: the first gen-3 run showed the failure this closes. The margin
peaked mid-run and the run then wandered well below it, but no checkpoint at the
peak survived — `latest.pt` had been overwritten and the snapshot cadence had not
yet fired. Annealing is the same lever that extracted extra quality from gen-1
after its first plateau.

**Three consequences forced by the margin's statistics** (data-model § 7.1),
which is what makes this more than a copy of the gen-1 code:

1. **Window-full guard.** The margin is only meaningful once the window is
   populated; without the guard an early round computed over a partly-filled
   window can pin `best` for the whole run.
2. **Lower bound on both patiences.** The margin lags the policy by ≈ half the
   window in rounds, so any knob keyed to "no new best for N rounds" must have
   `N > window_rounds` or it fires before the evidence can arrive. Combined with
   gen-1's `lr_decay_patience < patience`, the ordering is
   `window_rounds < lr_decay_patience < patience`.
3. **No rollback on decay.** Gen-1 anneals without reloading its best, and gen-3
   must too — more strongly, since its selection statistic is an optimistic
   maximum over a noisy series. Reloading `best_*.pt` on each decay would chase
   selection noise rather than progress.

**Alternatives rejected**: (a) *window = drafts-per-round* to remove the lag — it
makes every round an independent draw, which maximises max-selection bias exactly
where it hurts; raising `--drafts-per-round` and keeping a multi-round window
improves precision and lag together instead. (b) *Restore-best-then-decay* —
see (3). (c) *Patience on by default* — it would change the spec's "no automatic
stop" default contract for every existing invocation; opt-in preserves it.

**Not restored across runs**: the decay count is written to `rl_metadata` as
provenance but never read back, consistent with D13's no-`--resume` decision.

## D17 — Cumulative KL from a third resident model (added 2026-08-05)

**Decision**: keep a third resident `DraftAgentModel` holding `π_0` — the
learner's starting-checkpoint weights, frozen for the run — and report
`KL(π_0 ‖ π_{k+1})` on the movement axis beside the existing per-round
`KL(π_k ‖ π_{k+1})`. It is computed in the **same** batched `no_grad` sweep
(D9), as one extra forward per batch.

**Rationale**: per-round KL cannot distinguish "the policy is standing still"
from "the policy is creeping steadily". Displacement from small steps taken in a
consistent direction adds up, and KL grows with the square of that displacement,
so a per-round KL that rounds to zero can still correspond to material cumulative
travel. A second gen-3 run at `lr=1e-6` showed exactly this ambiguity: per-round
KL sat at 2e-5 for 84 rounds and every other movement figure was flat, yet
whether the policy had drifted meaningfully in aggregate was not answerable from
the log. `KL(π_0 ‖ π_k)` answers it in one number, which is the figure LR
calibration actually needs.

**Why a dedicated model rather than the anchor's service**: `π_0` is the
*learner's* starting checkpoint. It equals the anchor only when `--learner` and
`--frozen` name the same file — the quickstart's recommended setup, but not
required (§ 8.1 documents basing off gen-2 while anchoring to gen-1). Borrowing
the anchor would make the figure silently wrong in that case, and detecting
sameness by path string is fragile.

**Cost**: one more model resident on the device (~3× the agent's weight
footprint in total, well inside the 8 GB budget) and one more forward per sweep
batch. No second pass and no per-pick work — Principle VIII unaffected.

**Alternative rejected**: holding `π_0` on the host and moving it to the device
per round. It saves a few hundred MB of VRAM that is not scarce here, in exchange
for a transfer every round and more lifecycle code.
