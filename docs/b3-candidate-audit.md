# Phase 4.2 experiment ledger

Investigate missed balls on ball-v2. Use the environment and pinned cache
from b3-first-fit.md. Run sequentially, starting with no candidate_audit
folder under runs/b3_fit. Keep local weights, crop data and outputs private.

    python -m evaluation.ball_depth
    python -m evaluation.ball_gates
    python -m evaluation.ball_sweep train
    python -m evaluation.ball_sweep replay

Read audit.json for per-game counts and the original threshold curve.
Read sweep.json for full-candidate counts in TP, FP, FN order. The six
depth JSON files record losses, memory, fit times and metrics. Checkpoints
contain only parameters receiving gradients. Load these over the pinned
Probe by initializer name. No production model was changed.

## First failed gate

Use all 8,400 candidates. Count a correct candidate at clipped IoU >= 0.50
with valid geometry. Multiply objectness by ball probability. Require
class 0 to win, then take the highest score. These counts describe
successive necessary conditions, not independent causes.

| Confidence | No box | Low objectness | Product too low | Wrong class | Outranked | Correct |
|---|---:|---:|---:|---:|---:|---:|
| 0.35 | 47 | 389 | 12 | 0 | 4 | 174 |
| 0.05 | 47 | 308 | 12 | 0 | 19 | 240 |

At 0.35, removing the class gate left 174 TP and 45 FP. Checking class
first would exclude 19 reachable positives already lost to scoring.
Scoring by objectness alone with the class gate gave 182 TP and 54 FP.
Ball probability alone gave 273 TP and 357 FP. An oracle selecting from
the top five qualifying predictions could recover two extra hits at 0.35.

## Frozen objectness layer sweep

Use ten full-batch Adam steps per fold on cached inputs, one example per
eligible candidate. Balanced BCE averages positive and negative class means.
Focal loss uses gamma 2 without alpha. Full CUDA replay matched the cached
counts on every fold at both thresholds. Below are TP / FP at 0.35.

| Objective | 0.0003 | 0.001 | 0.003 |
|---|---:|---:|---:|
| BCE | 175 / 48 | 178 / 49 | 190 / 57 |
| Balanced BCE | 175 / 48 | 178 / 49 | 190 / 55 |
| Focal | 175 / 48 | 177 / 50 | 190 / 56 |

## Matched depth comparison

One epoch, fixed training anchors from the original model, same shuffled
order, accumulation over up to 16 eligible crops, binary cross entropy
normalized by candidate count. Adam at 0.001 on objectness. The deep arm
also updates connected upstream layers at 0.000001. 579 versus 23,264,403
parameters received gradients. No direct class or box loss. Shared features
can change localization and class scores. Compare depth within this pair
because the sweep above used a different number and size of updates.

| Held game | Original TP / FP | Frozen TP / FP | Deeper TP / FP |
|---|---:|---:|---:|
| 1 | 23 / 0 | 24 / 2 | 27 / 2 |
| 3 | 24 / 2 | 27 / 2 | 32 / 3 |
| 4 | 127 / 43 | 128 / 45 | 147 / 57 |
| Total at 0.35 | 174 / 45 | 179 / 49 | 206 / 62 |
| Total at 0.05 | 240 / 110 | 244 / 118 | 274 / 153 |

Peak PyTorch reserved memory was 846 MiB frozen and 1192 MiB deeper.
At 0.35, deeper F1 rose from the original 0.412 to 0.461. A retrospective
0.01-step threshold sweep of the original found 196 TP and 60 FP at 0.19
under a 62 FP budget. This descriptive comparison uses validation results.
It cannot select a deployment threshold independently.

Carry the deeper fit forward for validation. Retain the unchanged model
in production. Only four verified negatives, 489 of 626 positives from
one game, assisted reviews, related frames, repeated hyperparameter
comparisons and one seed limit inference. Validate with representative
background and continuous footage before adoption. Game 2 stayed unused.
