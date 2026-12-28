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
