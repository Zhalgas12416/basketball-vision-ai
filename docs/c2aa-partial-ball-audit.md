# C.2AA | Why partially visible balls disappear

This is an additional read-only audit of the same exposed positive-conditioned
640×640 crops, not a new full-frame detector benchmark. No video access,
inference, GPU, training or threshold tuning. Use the original full
8,400-row detector output cache and the prior frozen-head fresh replay.
Exact old dataset/model/cache pins and source order verified before the
audit. The original pooled metrics reproduce exactly: 174 TP/45 FP/
452 FN at .35, 240/110/386 at .05.

| State | Positives | Correct at .35 | No correct box | Objectness failure | Ball factor | Ranking |
|---|---:|---:|---:|---:|---:|---:|
| Visible | 580 | 174 | 36 | 354 | 12 | 4 |
| Partial | 46 | 0 | 11 | 35 | 0 | 0 |

A first-failure stage is a nested necessary condition, not an independent
causal estimate. For partials, the same 35 objectness failures and 11
geometry failures occur at .05. 38/46 partial boxes have maximum side
at least 24 native pixels, seven are 16–23 and one is 12–15; 32 of
the 38 larger partials fail objectness and six lack a correct box.
Thus resolution alone is not the distinguishing problem on these crops.
Among rows where a geometrically correct box exists at IoU≥0.50, the
best correct-candidate objectness median is 0.049626 for visible
(544 rows) vs 0.0001562 for partial (35 rows). Partial p25=0.0000223,
p75=0.002633, max=0.036818. Even the best correct partial proposal
cannot reach .05 using objectness alone. These are observed score
distributions, not calibrated probabilities of accuracy.

Source group counts for partials: game 4 21 objectness/8 geometry,
game 1 12/2, game 3 2/1. The 35/46 oracle coverage (76.1%) is not
achievable recall; it ignores false detections and confidence.
The prior original, class-only and objectness-only fits all produce
zero correct partial detections at both .35 and .05. The objectness
arm at .05 actually increases partial wrong-location alarms from 3
to 5. Prior deeper-arm results lack this visibility-specific breakdown;
do not infer performance from pooled improvements.

## Recommended bounded next hypothesis

The existing proposal boxes offer a supervision signal for 35 partials,
but the standard frozen-head training did not recover any. Negative
retraining was also ruled out by C.2Z exact-patch preflight. Prioritize
partial-specific positive evidence rather than global threshold, new
model sweep, or repeating a generic fine-tuning recipe.

Before any weight fitting (separate approval), audit which of the 35
correct-geometry partials survived the old top-64 cache and positive
IoU≥.50 eligibility; separate training-sampling exclusion from
insufficient positive supervision representation. The current 46
partials are highly source-imbalanced (29/14/3). Additional independently
labeled, realistic partial/blurred active balls and nontrivial
whole-frame evaluation are required. A matched hypothesis would use
the same fixed initial weights and game-separated folds, compare
original objective to a predeclared visibility-balanced sampling
or loss only, same step budget, no mosaic downsampling. Minimum
development gate: >=10/46 correct partial hits at .35, visible recall
loss <=2 pp, precision no worse, per-game reporting; more demanding
fresh source-disjoint full-frame event-critical gate remains +10 pp
recall, >=80% precision and <=5 pp absence alarm increase. Stop if no
valid training eligibility or independent test. No training
permission is implied by this document.

    python -m evaluation.partial_ball_audit --manifest <manifest> --manifest-sha256 <pin> --baseline <baseline.pt> --baseline-sha256 <pin> --replay <prior replay.json> --replay-sha256 <pin> --model-sha256 <pin> --out <new local report.json>
    python -m pytest -q tests/test_partial_ball_audit.py

8 synthetic tests passed; actual CPU audit reproduced original totals
and the partial subgroup counts above. No private records committed.

## Completed follow-up: previous training eligibility

The top-64 objectness-per-stride cache is a censoring mechanism.
The original full raw cache has 35/46 partials with correct boxes, but
the actual input to the prior frozen head fit retains positive IoU≥.50
anchors for only **9/46**. Of the 35 geometrically reachable partial
examples, 26 (74.3%) were absent from training's positive candidates.

| State/source | Crops | Crops with positive anchors | Positive anchors | Negative anchors |
|---|---:|---:|---:|---:|
| Visible (all) | 580 | 361 | 3,277 | 1,306 |
| Partial game 4 | 29 | 2 | 5 | 56 |
| Partial game 1 | 14 | 6 | 25 | 10 |
| Partial game 3 | 3 | 1 | 1 | 0 |
| Partial (all) | 46 | 9 | 31 | 66 |

Partial anchors are 31/(3277+31)=0.94% of the eligible positive
training anchors despite 46/626=7.35% of positive images. Loss
reweighting alone cannot recover the 26 omitted inputs. In a future
matched experiment, include known IoU≥.50 anchors **only in the
training partition**, alongside the unchanged original candidates,
with a deterministic per-image/per-stride cap. Preserve same optimizer
steps, initialization, and held-game full-output evaluation. No
reference location is supplied at inference. This changes training
supervision, not runtime ranking. First verify sparse/full anchor
indices and feature/logit parity. Cheap extraction need only touch
the 26 partially visible training-eligible images with missing
positive candidates (all 35 reachable if comparing anchors per image);
use the current local model and cache; one GPU stage. Reject any model
if false positive/precision or partial-recovery gates fail. Do not
start training without the required review.

Updated command adds `--features <frozen-features.pt> --features-sha256 <pin>`.
Actual CPU report verified counts; nine synthetic tests passed.

## Frozen supplemental anchor selection (PLAN ONLY)

The exact full raw cache reconstructs every old top-64 row byte-for-byte:
max absolute difference zero over all 630 crops. Fixed deterministic
selector picks up to four correct-IoU anchors per stride, highest IoU
first, lower native raw index on ties, **only** for the 26 partial cases
with no correct candidate in the original cache. It adds 79 anchors
(19/6/1 newly supervised examples in games 4/1/3; 60/15/4 anchors),
without replacing any existing anchors. No label-derived candidate index
is used at inference. New source-specific fold counts:

| Held game | Added training examples | Added training anchors |
|---|---:|---:|
| 4 | 7 | 19 |
| 1 | 20 | 64 |
| 3 | 25 | 75 |

The plan is pinned locally, no model or new features extracted. Reuse
the original cached features; if approved, extract only supplemental
features from 26 images (one pass, exact index and logit parity).
Control uses original feature data and fixed ten Adam steps at 0.001,
treatment differs only by the added 79 training anchors as appropriate to
each fold, and both use full 8,400-candidate held-source replay (not
oracle evaluation). Report precision, visible/partial counts and
paired outcomes; do not select checkpoints or tune thresholds post hoc.
12 focused anchor-selection and audit tests passed.

    python -m evaluation.partial_anchor_plan --manifest <manifest> --manifest-sha256 <pin> --baseline <baseline.pt> --baseline-sha256 <pin> --features <features.pt> --features-sha256 <pin> --model-sha256 <pin> --out <new local plan.json>
