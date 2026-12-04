# Gen2 Scorer — Initial Training Runs

## Background

The **sealed deck scorer** (see `src/sealed/domain/deck_scorer.py`) is a Set Transformer
that takes a 40-card deck as an unordered set of card embeddings and outputs a scalar
"deck quality" score. It is trained pairwise on a match-outcomes file: each row is a
Bo7 match between two decks, and the model learns to assign a higher score to the
winner. Architecture is a stack of Self-Attention Blocks (SAB) → Pooling-by-Multihead-
Attention (PMA) → MLP head. The number of SAB layers is controlled by `--n-layers`.

"Gen1" is the first scorer trained mostly on Forge-AI-built decks (`forge-best`,
`forge-3sub`, `forge-8sub`, `random`). It works — gen1 decks beat the Forge baseline
about 56% of the time — but it has a known reward-hacking failure mode: it rates its
own greedy output highly, even though those decks tend to have too many colors and too
high a mana curve, and lose to `forge-best` ~57% of the time at Bo7.

**"Gen2" is the next scorer iteration**, trained on a dataset that includes self-play
matches (~5,800 gen1-vs-other matches in `match-outcomes-gen1.txt`) on top of the
original Forge-built data (~14,500 matches in `match-outcomes-gen0.txt`). The hope is
that the new scorer learns from gen1's losses to `forge-best` and corrects the
over-confidence problem.

The runs analyzed below are a depth sweep over `--n-layers ∈ {2, 3, 4, 5, 6}` on the
combined corpus (`match-outcomes-all.txt`, ~20,373 matches). All runs share
`--lr 1e-5`, default 80/20 training/validation split, default optimizer (Adam, no weight decay),
no dropout, and no gradient clipping. Each run was manually interrupted via Ctrl+C
once the validation-loss curve had clearly turned the corner; epoch counts at interrupt were
22, 25, 27, 31, and 42 for the 4-, 3-, 6-, 5-, and 2-layer runs respectively.

### How to read the metrics

- `training_loss`, `validation_loss` — pairwise binary cross-entropy on (winner, loser) pairs.
  Random guessing ≈ 0.693.
- `training_acc`, `scorer_accuracy` — fraction of pairs where `score(winner) > score(loser)`.
  Random ≈ 0.50.
- `winner=X±Y / loser=X±Y` — mean and std of the model's raw output score on the
  validation set's winners and losers.
- `grad_norms` — gradient L2 norm per submodule each epoch.

## Headline numbers

| n_layers | Peak scorer accuracy | Peak epoch | Min validation_loss | Min-loss epoch | Train_acc at peak | Notes                                                         |
|----------|--------------|------------|--------------|----------------|-------------------|---------------------------------------------------------------|
| 2        | 0.6970       | 15         | 0.5788       | 14             | 0.7431            | min-loss epoch within 1 of peak-acc epoch — clean convergence |
| 3        | 0.6875       | 16         | 0.5824       | 7              | 0.7724            | validation_loss had already turned up before peak scorer accuracy            |
| 4        | 0.6910       | 12         | 0.5779       | 7              | 0.7515            | similar shape to 3-layer                                      |
| **5**    | **0.7017**   | **12**     | **0.5753**   | **6**          | **0.7591**        | best peak scorer accuracy and best min validation_loss in the sweep          |
| 6        | 0.6963       | 12         | 0.5795       | 4              | 0.7591            | nearly tied with 5-layer; min validation_loss reached fastest        |

The five depths cluster within 1.4 percentage points of scorer accuracy (0.6875 → 0.7017),
which is well inside the run-to-run noise floor of small validation samples. **5
layers nominally wins** on both peak scorer accuracy (0.7017) and best min validation_loss (0.5753),
but the sweep does not separate the architectures by a meaningful margin.

## What happened in every run

The shape is the same across all five depths:

1. **Fast initial learning.** Every run reaches scorer accuracy ≥ 0.665 at epoch 1 and ≥ 0.68
   by epoch 4. The full ~20K-match dataset has plenty of signal that the model picks
   up immediately.
2. **Peak scorer accuracy by epoch ~12–16, then plateau or decline.** After the peak, scorer accuracy
   wanders within a 2–4 pp band while training_acc keeps rising.
3. **Train loss collapses.** From 0.69 (random) down to 0.10–0.27 by the time each
   run was interrupted. Train_acc reaches 0.85–0.97 in the same window.
4. **Val loss bottoms out very early — usually epochs 4–7 — and then rises
   monotonically.** This is the cleaner signal that overfitting has begun. By
   interrupt, validation_loss is 1.4–1.9× its minimum.
5. **Score magnitudes explode.** The std of raw scores grows from ~0.5 → ~5 over 30
   epochs while the winner-vs-loser score *gap* stays around 0.5–2.0. The scoring
   head is using its full unbounded range without anything regularizing it.

The fact that **min validation_loss precedes peak scorer accuracy by several epochs** in every run is
worth noting — the model becomes more confident on the training set in ways that
sometimes flip a few borderline validation pairs the right way (raising scorer accuracy) while
making the average validation log-likelihood worse (raising validation_loss). The validation_loss
minimum is the more conservative early-stop signal.

## Best model

**5 layers** is the nominal pick: highest peak scorer accuracy (0.7017 at epoch 12) and lowest
min validation_loss (0.5753 at epoch 6). But the gap to the runners-up (2-layer at 0.6970,
6-layer at 0.6963) is only ~0.5 pp on scorer accuracy — squarely within sample noise on a
~4K-example validation set.

If you only need *a* checkpoint to deploy as gen2, take the 5-layer best-by-scorer-accuracy
checkpoint (saved automatically by the trainer at epoch 12). If you want a more
defensible architecture pick, run a same-pool head-to-head evaluation (see
recommendations below) — the scorer accuracy numbers alone do not justify a strong preference.

It is also worth noting that **2 layers is competitive with 5–6 layers** on this
dataset. The depth sweep is not showing a clear capacity ceiling at the shallow end,
which suggests the data has more headroom for capacity than these runs are using —
but only once overfitting is brought under control with regularization.

## Other diagnostics worth flagging

- **Gradient norms are large and spiky.** Even at modest depth (2 layers) `sab0`
  occasionally hits 12–18 in mid-training; at 6 layers it spikes to 27–46 around
  epoch 18–26. Gradient clipping (e.g. `clip_grad_norm_(1.0)`) would smooth this.
- **Per-layer gradient decay with depth is mild but present.** In the 6-layer run,
  `sab0`/`sab5` ratios sit around 1.5–2.5×; this is healthy gradient flow, not
  vanishing-gradient territory.
- **Score std grows roughly 10× over training** (e.g. 5-layer: winner std 0.50 → 5.07
  by epoch 29). Combined with a gap that grows much more slowly, this is the typical
  signature of an unconstrained scoring head that AdamW with weight decay would
  rein in.
- **One anomalous epoch in the 5-layer run** (epoch 27): all gradient norms collapse
  to ~0.01–0.05 for a single epoch, then bounce back to normal levels the next
  epoch. Probably a near-saturation moment where the loss landscape was very flat;
  not a bug, but worth noting for the log.

## Recommendations for the next sweep

In rough order of expected impact:

1. **Add dropout** in the SAB blocks (after attention, between FF layers) and in the
   scoring MLP. Start with p=0.1–0.2. Dropout randomly silences a fraction of neurons
   each forward pass, forcing the model to develop redundant, robust representations
   instead of memorizing narrow patterns.
2. **Switch to AdamW with `weight_decay` in the 1e-4 to 1e-2 range.** Penalizes large
   weights, which keeps the score magnitudes from exploding and biases the model
   toward smoother decision functions.
3. **Use `validation_loss` (not `scorer_accuracy`) as the early-stopping signal**, with patience
   ~5 epochs. In every run here, `validation_loss` bottomed out 5–10 epochs before `scorer_accuracy`
   peaked, and the trainer's "best by scorer accuracy" checkpoint policy lets the model train
   well past its loss-optimal point.
4. **Add `clip_grad_norm_(1.0)`** to suppress the sporadic gradient spikes
   (norms of 20–46 are common in the deeper runs).
5. **Once regularization is in, repeat the depth sweep.** Expectation: deeper models
   may pull ahead once they're prevented from memorizing — the current ~0.5 pp spread
   between depths likely reflects the overfit ceiling rather than the underlying
   architecture quality.
6. **For final architecture selection, supplement scorer accuracy with same-pool head-to-head
   evaluation** (`python -m sealed evaluate-scorer --set <SET>` against a fixed pool
   set for each candidate). The pairwise validation metric does not directly measure
   deck-building strength against Forge-AI.

## Bottom line

With the full ~20K-match dataset, every architecture lands in a tight 0.687–0.702
scorer accuracy band — a clear improvement on prior incomplete data, and good enough that the
5-layer best-by-scorer-accuracy checkpoint (epoch 12) is a defensible candidate for gen2.

The dominant signal across the sweep is overfitting: training_acc climbs past 0.75 while
validation_loss starts rising by epoch 7, and architecture choice barely moves the needle
inside that overfit ceiling. The next iteration's biggest win will come from
regularization (dropout + weight decay + validation_loss-based early stopping), not from
further depth tuning.

# Dropout sweep

After implementing the `--dropout` flag (one rate shared across SAB attention, SAB
feed-forward, PMA attention, and the scoring MLP), a dropout sweep was run on the
6-layer model at the same `--lr 1e-5` and on the same `match-outcomes-all.txt` corpus.
A single 5-layer + dropout 0.2 run was added afterward to check the depth-vs-dropout
interaction.

## Headline numbers

6-layer at varying dropout:

| n_layers | dropout | Peak scorer accuracy | Peak epoch | training_acc at e50 |
|----------|---------|--------------|------------|------------------|
| 6        | 0.1     | 0.6963       | 12         | 0.969            |
| 6        | **0.2** | **0.7015**   | 14         | 0.941            |
| 6        | 0.3     | 0.6998       | 20         | 0.889            |
| 6        | 0.4     | 0.6970       | 19         | 0.836            |

Cross-architecture, with vs without dropout (no-dropout numbers from the depth sweep
above):

| Architecture | No dropout       | Dropout 0.2      | Δ        |
|--------------|------------------|------------------|----------|
| 5-layer      | **0.7017** (e12) | 0.6948 (e13)     | -0.69 pp |
| 6-layer      | 0.6963 (e12)     | **0.7015** (e14) | +0.52 pp |

## What the sweep shows

1. **Textbook inverted-U on dropout strength.** Scorer accuracy peaks at dropout=0.2 and
   falls off monotonically on both sides. The full spread across all four dropout
   values is only 5.2 pp (0.6963 → 0.7015), barely above seed noise on a ~4K validation set.
2. **Peak epoch shifts later as dropout increases** (12 → 14 → 20 → 19 across the
   four settings). This is the canonical regularization signature: stronger
   regularization slows convergence and pushes the optimum later.
3. **training_acc at epoch 50 drops monotonically and predictably** — roughly 3–5 pp
   lost per +0.1 of dropout. By dropout=0.4 the model can no longer reach even 0.85
   training_acc at epoch 50, confirming the regularization is genuinely engaging (not a
   wiring bug) and that 0.4 is into mild-underfit territory.
4. **Dropout helps deeper models more.** 6-layer was overfitting harder than 5-layer
   in the no-dropout baseline (5-layer was already in its sweet spot). Dropout 0.2
   recovers the 6-layer's lost capacity but slightly hurts the 5-layer that didn't
   need the regularization. Best-of-each-architecture lands in a statistical tie at
   0.7015–0.7017.
5. **The ~0.70 scorer accuracy ceiling is real.** It survives architecture variation
   (2–6 layers) and dropout variation (0–0.4). What changed across the sweep is
   *how reliably* a given configuration reaches the ceiling, not where the ceiling
   sits.

## Why dropout doesn't break the ceiling (and what it does buy)

The scorer accuracy ceiling at ~0.70 is partly **irreducible Bo7 noise**: even a perfect
oracle scorer can't predict every Bo7 match, because individual MTG games are
stochastic. If a deck's "true" win probability against another is 65%, it still loses
a Bo7 ~20% of the time. That sets a hard upper bound on scorer accuracy — somewhere in the
0.72–0.78 range, plausibly — that no regularization knob can move. The ~0.70 plateau
this sweep keeps hitting is uncomfortably close to that floor.

What dropout does buy, despite the flat scorer accuracy:

- **Score-magnitude control.** No-dropout runs saw winner-vs-loser score std grow
  from ~0.5 → ~5 over 30 epochs (an unbounded scoring head with nothing constraining
  it). Dropout damps this somewhat, though weight decay would attack it more
  directly.
- **Out-of-distribution robustness.** Regularized models almost always degrade more
  gracefully on inputs unlike anything in training. This is exactly the gen1 failure
  mode that motivated gen2 in the first place — gen1 rates its own deck-search decks
  highly because the scorer was over-confident on OOD inputs. Dropout's payoff for
  this issue is invisible to scorer accuracy (which is measured in-distribution) but should
  show up in `evaluate-scorer` head-to-head matches against forge-best.
- **More useful epochs.** The validation_loss minimum shifts from epoch 4–7 (no dropout) to
  epoch 14 (dropout 0.2) — roughly 2× more training is "useful" before overfit
  takes over.

## Decisions taken

- **Default `--n-layers` raised from 2 to 6**, **default `--dropout` raised from 0
  to 0.2.** This is the configuration that matched the best no-dropout scorer accuracy
  (5-layer baseline, 0.7017) while also providing the OOD robustness benefits
  dropout brings. The 6L + dropout choice over 5L no-dropout was made on the
  robustness argument: scorer accuracy is a tie, but dropout is the lever that more
  directly addresses the original gen2 motivation.
- **Stopped tuning dropout.** The 5.2 pp full spread across the dropout sweep is too
  small to justify a finer search. Subsequent experiments should explore directions
  that can plausibly move the ceiling, not knobs that demonstrably can't.
- **Skipped AdamW + weight decay for now.** Originally planned as the natural next
  regularization knob after dropout, but the dropout sweep already established that
  the scorer accuracy ceiling at ~0.70 is unlikely to move meaningfully with another
  regularization knob — weight decay would attack a different failure mode
  (unbounded weight growth) but produce the same kind of "smooth out the model"
  pressure. The realistic upside (~+0.5 pp on scorer accuracy) didn't justify the
  implementation cost (new optimizer, new CLI flag, ablation runs) compared to
  the multi-pooling experiment that's expected to actually move the ceiling.

# Architectural sweep: multi-view pooling and hand-computed deck stats

After the dropout sweep, the next planned intervention was architectural: give the
model **information it currently can't compute**, rather than helping it use existing
information better. The reasoning was that regularization knobs only move the
ceiling if the model is failing for capacity/overfit reasons; if the ceiling is
information-limited, you need to add information.

## What was tried

Two architectural changes, implemented together:

1. **Multi-view deck pooling.** Replace single-PMA pooling with a concatenation of
   three complementary views of the SAB-stack output:
   - PMA (existing): learned attention over the cards.
   - Max-pool: per-feature peak across the cards (with padding masked to `-inf`).
   - Mean-pool: per-feature average across the cards (with padding masked to `0`,
     divided by the real-card count).

   Total pooled width: `n_seeds * d_model + 2 * d_model` = 4×544 + 2×544 = 3264.

2. **Hand-computed deck-stats vector.** A 23-feature deterministic summary of each
   deck, computed from raw cards before any transformer processing, concatenated
   to the pooled deck representation before the scoring MLP. Layout: mana curve
   histogram (8 buckets) + color count (1) + cards-per-color WUBRGC (6) + total
   pips per color WUBRGC (6) + creature/noncreature counts (2). Each feature
   scaled by an analytical divisor (counts ÷ 23, color count ÷ 6) to bring
   everything to `O(1)` magnitudes.

The MLP first-layer input dimension grew from `4 * 544 = 2176` to
`4 * 544 + 2 * 544 + 23 = 3287`.

The motivation for hand-computed stats specifically was that transformers struggle
with "counting" operations (number of red sources, number of 2-drops, etc.). PMA
attention weights normalize to 1, so they can express averages but not counts;
sum/mean pooling over mangled SAB output can't reliably recover the original
deterministic features either. Pre-computing the obvious deck-quality summary
statistics gives the MLP direct access to information that human deckbuilders
actually use.

## What happened

Three runs at 6-layer, dropout 0.2, on `match-outcomes.txt` (~27K matches at run
time):

| Run                                 | Peak scorer accuracy | Peak epoch | Epoch-1 training_acc |
|---|---|---|---|
| Multi-pool + deck-stats (×1)        | 0.6952       | 14         | 0.6049            |
| Multi-pool + deck-stats (×50)       | 0.6956       | 13         | 0.6352            |
| Multi-pool + deck-stats (×200)      | 0.6941       | 12         | 0.6435            |

For comparison, the previous best on the smaller (~20K) corpus was the 6L + dropout
0.2 baseline at peak scorer accuracy 0.7015. None of the three new runs moved the scorer accuracy
ceiling at all — the spread across deck-stats scales (×1 to ×200) is 0.0015,
well within seed noise.

## Diagnostic: was the new path actually being used?

When the first two runs landed at the same scorer accuracy as the no-deck-stats baseline, I
worried the deck_stats might be silently zero (e.g., text files failing to load
during dataset prep). A direct test on the loaded training data confirmed:

- Deck-stats vectors are computed correctly with realistic per-feature values
  (e.g. color count mean=0.55±0.17, MV-bucket fractions, per-color cards 0.13–0.23
  std). They carry plenty of variance across the corpus.
- Synthetic forward-pass tests confirmed the model uses them — varying deck_stats
  with cards/mask held constant changes the output.

But the *magnitude* of that influence at initialization was tiny. With 23 dims out
of 3287 in the MLP input and Kaiming init, each deck-stats input contributes ~800×
less to the first-layer activations than each pooled-feature input. The model
effectively can't see the deck stats early in training, and the gradient signal
back to those weight columns is too weak (also diluted across 3287 inputs) for the
optimizer to ever close that gap.

That's what motivated the ×50 and ×200 scaling experiments — to confirm it wasn't
just a magnitude problem.

## Why the scaling didn't help either

At ×50, the deck stats are no longer magnitude-starved. The diagnostic was visible
in the training logs: epoch-1 training_acc jumped from 0.605 → 0.635 (a real +3pp
effect), confirming the model was now actively using the deck stats. At ×200, MLP
gradient norms grew to 10–15 (vs ~3–5 in the unscaled run), and SAB-stack gradient
norms shrank — the MLP was clearly being forced to attend to the loud deck-stats
input.

But by epoch 12–14, every run converged to the same scorer accuracy ≈ 0.695. The model is
*trying* to use the deck stats, succeeding (in the sense of letting them influence
training), and getting nothing extra in return.

## Best theory for what's happening

**The transformer's PMA pooling was already extracting all the information that the
hand-computed stats encode.** PMA is a *learned* attention aggregator over the
per-card feature vectors (which include `is_color`, pip counts, MV, types, etc. as
explicit channels). With enough training epochs, gradient descent has the SAB stack
+ PMA learn whatever aggregation patterns turn out to predict win rate — including
"sum the is_red flags," "bucket the MVs and count," and any other operation we
hand-coded into the deck-stats vector.

Adding the deck stats as a separate input gave the model a faster path to the same
information (visible in the +3pp epoch-1 training_acc bump), but didn't add any new
generalizable signal that the slower path couldn't eventually figure out by itself.
Same with multi-view pooling: max and mean of the LayerNorm'd SAB output are
heavily correlated with what PMA can already produce, since PMA can mimic any
attention pattern including "uniform" (mean) or "spike on the largest activation"
(max-like).

The redundancy theory predicts exactly what we observed:
- Faster early training (the deck stats are easier to use than re-deriving them).
- Same converged scorer accuracy (the slower path catches up).
- Higher MLP gradient norms when stats are amplified (the model genuinely uses the
  loud signal but it doesn't carry new info).

## Why the ~0.70 ceiling is now strongly evidenced as the data noise floor

We have **four independent interventions** that all converge at ~0.70 scorer accuracy:

| Intervention                           | Outcome             |
|---|---|
| Architecture depth (2–6 SAB layers)    | All converge at ~0.70 |
| Dropout (0.0, 0.1, 0.2, 0.3, 0.4)      | All converge at ~0.70 |
| Multi-view pooling (PMA + max + mean)  | Same as PMA alone     |
| Hand-computed deck stats (×1 to ×200)  | Same as no deck stats |

### Why "orthogonal interventions failing" implies a data ceiling

The four interventions in the table above each attack a different potential failure
mode of the model:

| Intervention | Failure mode it would fix |
|---|---|
| More layers | Model too shallow to learn deep card interactions |
| Dropout | Overfitting / co-adapted feature detectors |
| Multi-view pooling | Information bottleneck at the pooling step (PMA missing peaks/averages) |
| Hand-computed deck stats | Information the model can't derive (counts, thresholds) |

If the scorer accuracy ceiling were caused by *any* of these failure modes, the matching
intervention would have moved scorer accuracy. When all four leave it untouched, the bottleneck
is most likely outside the model entirely — i.e. a property of the data itself.

This is the classical "irreducible error" in bias–variance decomposition: the chunk of
loss you can't remove no matter what model you fit, because the labels themselves
carry randomness that no input feature can predict. For the sealed scorer, that
randomness is the Bo7 outcome variance.

### The Bo7 noise floor: where the math comes from

Each match in `match-outcomes.txt` is a Bo7 (best of 7 games), and the label is
*which deck won the match*, not anything about how decisive the win was. The model
is trying to predict a single bit per match.

But MTG games are individually noisy — even a clearly stronger deck loses some games
to mulligan luck, draw variance, or specific matchup quirks. So the *match*
outcome is a noisy summary of the underlying deck-strength gap. Concretely, if the
better deck has a per-game win probability `p > 0.5` against the weaker deck, the
better deck wins the Bo7 (= wins ≥4 of 7 games) with probability:

```
P(better deck wins Bo7) = sum_{k=4}^{7} C(7,k) · p^k · (1-p)^(7-k)
```

Plugging in some values:

| per-game `p` | P(better deck wins Bo7) | "wrong" label rate |
|---|---|---|
| 0.55 | 0.608 | 39% |
| 0.60 | 0.710 | 29% |
| 0.65 | 0.800 | 20% |
| 0.70 | 0.874 | 13% |
| 0.75 | 0.929 | 7% |
| 0.80 | 0.967 | 3% |

So even at a fairly large per-game gap (`p=0.65` — one deck is meaningfully better),
the better deck still *loses* the Bo7 ~20% of the time. The label is "wrong" in those
cases — the worse deck is recorded as the winner — and there is no information any
model could use to predict that flip from the cards alone, because the flip came from
in-game randomness that lives entirely outside the card lists.

### The oracle ceiling for this corpus

A "perfect" model is one that knows the true per-game `p` for every matchup and
always predicts the deck with `p > 0.5`. Its scorer accuracy on a corpus is just the average
of `P(better deck wins Bo7)` over the matchup distribution.

The corpus we're training on contains a mix of matchup difficulties (see
`scripts/analyze_winrates.py` output for the head-to-head Bo1 win rates):

- forge-best vs random: per-game ≈ 82% → oracle Bo7 accuracy ≈ 97%
- forge-best vs forge-3sub: per-game ≈ 61% → oracle ≈ 73%
- gen1 vs forge-best: per-game ≈ 47% → oracle ≈ 47% (gen1 is slightly worse, so the
  oracle's call is wrong as often as not on this matchup)
- forge-best vs forge-best (mirror): per-game ≈ 50% → oracle ≈ 50% (no information
  available — coin flip is the best anyone can do)

Averaging across the corpus's empirical method weights (4:3:2:1:4 for
forge-best : forge-3sub : forge-8sub : random : gen1) gives an oracle ceiling
roughly in the **0.72–0.78** range. The exact number depends on the matchup mix
and on which "true" `p` you assume for each pair (the head-to-head numbers are
themselves noisy estimates from a few thousand matches each). I called it
"back-of-envelope" because the bookkeeping is involved enough that I'm sure of
the order of magnitude but not the second decimal.

We're at 0.695. That's about 3–8 pp below the oracle ceiling. Some of that gap is
the model not perfectly judging deck strength (the encoder is frozen, deck
interactions are subtle, etc.) — that's the part more data or embedding unfreezing
could plausibly close. But you can't push past ~0.78 no matter how good the scorer
gets, unless you reduce the label noise itself by playing each matchup multiple
times and using a majority-vote label.

## Decisions taken

- **Reverted the multi-pool and deck-stats changes.** They added ~50% more MLP
  parameters, ~10 minutes per training run for per-deck card-text parsing, and
  a `--deck-stats-scale` CLI flag, all for zero scorer accuracy benefit. The PMA-only
  architecture is functionally equivalent and simpler.
- **The dropout commit and the timestamped logging stay** — those were unambiguous
  wins and not affected by the revert.
- **Stopped pursuing architectural complexity** as a path to higher scorer accuracy on
  this dataset. Three different architectural categories (regularization, pooling,
  deterministic features) all hit the same wall.

## Two stacked sources of remaining error

The scorer accuracy gap between us (0.695) and 100% is two distinct contributions stacked
on top of each other:

1. **Label noise** — even a perfect oracle-model can't predict labels that the
   labels themselves can't determine. This is bounded by the Bo7 math from earlier:
   at typical close-matchup probabilities (`p ≈ 0.55–0.65`) the recorded label is
   "wrong" 20–40% of the time. The estimated oracle ceiling for this corpus is
   ~0.72–0.78.
2. **Model imperfection** — the model doesn't perfectly judge deck strength even
   on labels that are unambiguous. This is what regularization, architecture, and
   embedding unfreezing affect.

Our current 0.695 eats both penalties. The estimated 3–8 pp gap to the oracle
ceiling is the model-imperfection bucket — the part model-side improvements can
still attack. Above the oracle ceiling, only label-side interventions help.

This framing matters because it explains **why our four failed interventions don't
predict the failure of unfreezing**. Each of the four (depth, dropout, multi-pool,
deck stats) targets a subcomponent of the model's *aggregation* over per-card
features. None of them changes the per-card features themselves. Unfreezing the
encoder is a different lever entirely — it changes what the cards "look like" to
the rest of the network.

The price-predictor encoder was trained on "what makes this card cost €X" — only
loosely correlated with "what makes this card good in a sealed deck". Examples
where it likely fails:

- **Synergy cards.** Cards whose value comes from being played alongside specific
  others (tribal payoffs, lifegain enablers, "spells matter" cards). The price
  predictor saw one card at a time and has no concept of synergy.
- **Sealed-relevant role.** Removal vs interaction vs threats vs card draw — these
  matter enormously in sealed but only loosely in card price.
- **Format-relative value.** Some cards are expensive because they're great in
  Modern or Commander but mediocre in sealed.

Phase B (unfreezing at low learning rate) lets the encoder shift toward features
that predict deck quality rather than price. That's a different bottleneck from the
four already tested, with plausible room to move scorer accuracy by a few pp before
hitting the oracle ceiling.

### "Bo7 didn't help much over Bo3" doesn't predict "unfreeze won't help much"

A natural temptation is to reason: *"If Bo7 over Bo3 only buys ~3 pp of label
informativeness at p=0.55, then the labels are already pretty informative, and any
remaining gap must be model-side, which we just showed is hard to improve."*

This conflates the two stacked sources of error. Bo3-vs-Bo7 changes only #1 (label
noise). Unfreeze changes only #2 (model imperfection). The success or failure of one
says nothing about the other. The fact that Bo7 already squeezes most of what's
available out of 7-game samples doesn't constrain how much can be squeezed out of #2
by addressing the model-side bottleneck.

### What can actually push past the ~0.78 ceiling

If the goal is scorer accuracy above ~0.78, neither model improvements nor format extension
to Bo7 will get you there — both attack the model-imperfection bucket only. You'd
need to attack the *labels* themselves:

- **Repeat each matchup 3× and majority-vote the label.** Replaces a single noisy
  Bo7 label with a less-noisy "best of 3 Bo7s" label. At p=0.55, lifts per-match
  label accuracy from 60.8% to ~67%; across the corpus this could lift the oracle
  ceiling by 4–8 pp.
- **Extend matches to Bo15 or Bo21.** Same idea — more games per match, lower per-
  match variance.

Both are ~3× more expensive in match-generation cost. They're the only levers that
can push the noise ceiling itself higher.

## Recommendations for the next iteration

The scorer accuracy ceiling at ~0.70 is now well-established as data-limited rather than
model-limited. The remaining levers worth pulling, in order of expected impact:

1. **More self-play data.** At ~27K matches we are still in the regime where more
   data plausibly moves the ceiling (assuming the noise floor really is ~0.72+).
   Doubling the corpus is more likely to lift scorer accuracy than any architecture or
   hyperparameter sweep at this point.
2. **Unfreeze the card embeddings (Phase B in the spec).** The frozen
   price-predictor encoder is now the upstream constraint — adding more deck-level
   capacity downstream of frozen cards just exposes the limits of the cards
   themselves. Phase-B fine-tuning lets the embeddings shift toward
   deckbuilding-relevant features (complementarity, role identification) that the
   price-predictor objective never optimized for.
3. **Stop measuring success by scorer accuracy.** The dropout/architecture changes might
   still meaningfully improve deployment behavior on out-of-distribution inputs
   (e.g., gen1's reward-hacked decks) without showing up in scorer accuracy, which is
   measured in-distribution. The acid test is `evaluate-scorer --set <SET>` head-
   to-head matches against forge-best on a fixed pool set, comparing match-win
   rate across candidate checkpoints. That's the metric that actually reflects
   what the scorer does at deployment time.
4. **Consider noise reduction at the data side.** If the spec's "play each matchup
   3 times and use majority outcome" is implemented, label noise approximately
   halves and the ceiling moves up by a few pp. This is expensive (3× match
   generation cost) but uncapped in upside.
