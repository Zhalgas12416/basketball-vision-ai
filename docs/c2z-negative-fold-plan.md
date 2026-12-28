# C.2Z | Negative-data comparison, preregistration only

C.2W nominated 60 patches; C.2Y let a named human review all 60.
There are now 35 verified negative patches (16 hard nominations, 19
background) and 25 visible-ball exclusions (19 hard, 6 background).
None are uncertain. Only 2 of 16 accepted hard nominations had the
cached nomination score at least 0.35, and only 1 reached 0.42. At 0.35
7 other hard nominations contained a physical basketball. Note that
the cached nomination scores were from retained views, not fresh
inference on the new exact regions; the label does not establish whether
the visible ball was active. Treat this as a warning about target
semantics, not an object detector precision estimate.

## Existing evidence and recoverable failure

The unchanged box-based detector has 579/626 correct candidate boxes
before confidence/ranking (92.49% oracle upper bound on those crops).
At 0.35 it selected 174/626; the prior candidate audit attributed
389 misses to low objectness, 12 to product confidence, four to ranking,
47 to unavailable boxes. The first frozen objectness fit improved TP
174 to 178 but FP 45 to 49. Deeper adaptation improved 174 to 206,
FP 45 to 62. Neither proves event recovery or held-out generalization.
Negative-only data cannot directly teach localization of missing
or partial balls and could worsen recall. A precision-oriented matched
test isolates the data effect before any deeper retraining.

## Frozen plan

The old ball-v2 package contains 630 crops (626 positives, 4 previously
verified backgrounds). The new 35 negatives are separate; 0 exact
native array overlaps, 9 within-new and 5 new/old near-duplicate pairs
within source, no crossing between included source groups. Same source
groups keep correlated near pairs on one side of each fold. No reserved
game, time-forward test, raw source reprocessing, model weights or
label changes. Old and new index spaces are explicit.

| Validation game | Old positive | Old negative | Added negative | Old training | Added training |
|---|---:|---:|---:|---:|---:|
| 4 | 489 | 4 | 20 | 137 | 15 |
| 1 | 67 | 0 | 2 | 563 | 33 |
| 3 | 70 | 0 | 13 | 560 | 22 |

The local plan binds the exact old manifest, feature cache, human review,
receipt, patch hashes and overlay. Independent CPU-only loading of the
frozen feature cache verified manifest/model pins, group sequence,
positive mask, tensor shapes and CPU placement (630 × 2 × 3 × 64 ×
192). Reuse the 630 cached rows. No old inference is necessary to fit.

## Proposed (not executed)

1. After review, extract **only 35** new patch features using the same
   pinned native 640 BGR probe and verify top-64 candidate and full-output
   baseline parity, with the same 8 GB sequential GPU bound. Preflight:
   if the original detector makes fewer than three false alarms on the
   35 added negatives at fixed 0.35 confidence, stop fitting; too few
   recoverable primary-threshold errors for a meaningful experiment.
2. If preflight passes, compare immutable original detector, a matched
   frozen objectness-head control using the 630 original crops, and the
   identical fit plus verified new training negatives. Same per-fold
   source exclusions, exact prior head initialization, 10 full-batch
   Adam steps at 0.001, original BCE and candidate rules. The original
   and added held-game crops are identical for all arms; no selection
   from observed results. This isolates new data, not step count.
3. Gate: at fixed 0.35 reduce false alarms on the common held-game
   cohort versus matched control, no precision decline, pooled positive
   recall loss no more than 2 percentage points, no game loss more than
   5 pp. Report exact counts, source-level results, partial/visible
   breakdown, 0.05 sensitivity and full-candidate parity. Stop if any
   gate fails. Report paired inference latency and peak memory.
4. No conclusion about live-game identity from a physical ball label.
   For a product gate require a fresh source-disjoint full-frame,
   event-critical benchmark (+10 pp ball recall, >=80% precision,
   <=5 pp increase in confirmed absence alarms) and separate active vs
   inactive-ball reference. Never tune on the frozen time-forward test.

This is routine planning only. No training, GPU inference, paid calls,
default detector changes, or merge has occurred. Source-separated
synthetic tests and prior review UI tests: 24 passed. The actual
manifest planner ran successfully on all 35 reviewed negatives.
