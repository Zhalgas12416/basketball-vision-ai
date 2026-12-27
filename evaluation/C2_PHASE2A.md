# C.2A | Cached player selection

**No production change.** The development lock gained 100 matches and removed
592 active-player false positives versus calibrated confidence, but fell 190
matches short of 3,299 (85%). The paired recall interval includes zero.
The worst game lost 51 matches. Stop here for review.

## Protocol

Base e688c9b. Run `python main.py evaluate --diagnostic c2-selection` from
the project root with the pinned local archives, weights, caches and review.
The CLI writes a unique ignored directory under runs/multigame. No detector
forward pass, training, NMS tuning or rescue. Use complete.json as success marker.
See [pooled curve](C2A_CURVE.csv) and [locked game counts](C2A_GAMES.csv).
Local *_games.csv contains all points. *_delta95.json gives paired intervals.

Development has four cached pilot images per game (8 games, 269 players).
Calibration has 28 per game (16 games, 3,881 players). Both have prior exposure.
The fixed role policy and confidence tables predate this audit. No verified
untouched labeled game with a compatible pool was available. The historical
36-game final benchmark was already examined. No final frames were scored.

The input plan checks the original detection archive, split manifest, YOLOX
weights, policy, proposal file hashes and disjoint games. Raw tensor identities,
checksums and decoded full-view boxes, scores and assignments are checked.
The crop study has no creation-time tensor hashes for the additional strips.
We pinned the existing snapshots at audit time, checked pilot IDs, full-view
agreement, native xyxy bounds, source dimensions and labels, and reproduced
historical per-game crop counts and IoUs. This cannot prove original strip
provenance or detect every pre-audit alteration. Review codes reproduce the
Phase 1 adjudication on the same 240 proposals. They do not label other pools.

Each arm filters the identical 10,364 full-plus-strip proposals already above
0.50. Confidence uses detector score. Geometry and role independently set
the other block to its training mean in the existing combined logistic model,
keeping its intercept. Geometry includes floor color, perspective, relative
height, aspect and foot row. Role uses uniform and appearance descriptors.
Combined uses both blocks. These scores are not calibrated probabilities.
No tracked motion, metric homography, signed boundary distance or verified
inbound labels exist for this broadcast sample. Missing signals use existing
unknown indicators. No hard boundary rule or manually drawn polygon was used.

Rematch every subset against players and officials together, one-to-one at
IoU >= 0.50. Precision counts only players as positives. Officials are valid
person detections. Unmatched boxes include unknowns and duplicates. The full
and calibrated baselines are external comparators with different proposals.
Small means <64 input pixels tall. Crowded means reference IoU >=0.30 with
another person, a proxy rather than an occlusion annotation.

## Results

The shared grid is in configs/c2_selection.json. Maximize development combined
recall at precision >=67.44%, breaking ties by precision. The 0.60 lock gave
229/269 matches on 312 predictions (85.13% recall, 73.40% precision). Development
crowded hits dropped from 19 to 17 of 36, a warning. Only the combined lock
is confirmatory within this protocol. The following other grid points describe
the exploratory calibration curve.

| Method | TP / proposals | Officials | Unmatched | Recall | Precision | Mean matched IoU |
|---|---:|---:|---:|---:|---:|---:|
| Full | 2826 / 4203 | 553 | 824 | 72.82% | 67.24% | .852 |
| Calibrated | 3009 / 4462 | 585 | 868 | 77.53% | 67.44% | .847 |
| Pool confidence .50 | 3341 / 10364 | 789 | 6234 | 86.09% | 32.24% | .867 |
| Confidence .80 | 2177 / 2997 | 415 | 405 | 56.09% | 72.64% | .899 |
| Geometry .50 | 2936 / 4303 | 564 | 803 | 75.65% | 68.23% | .870 |
| Role .90 | 1860 / 2365 | 27 | 478 | 47.93% | 78.65% | .873 |
| Combined .20 | 3299 / 5980 | 488 | 2193 | 85.00% | 55.17% | .868 |
| Combined .50 | 3183 / 4329 | 228 | 918 | 82.01% | 73.53% | .869 |
| **Combined .60** | **3109 / 3970** | **180** | **681** | **80.11%** | **78.31%** | **.870** |

At .20 the combined arm has exactly the minimum TP count. It would need
to remove 1,089 further false positives with zero TP losses. No tested
point reached both gates. The .50 point is post hoc and cannot replace the lock.

Geometry .20 retained 3,280/3,341 original TP boxes (98.17%) but rejected
only 126/183 reviewed spectators and bench (68.85%). At .35 it rejected
155/183 but retained only 3,204/3,341 (95.90%). No grid point passed the
geometry screen. Combined .60 retained 3,109 original TPs, 7/160 spectators,
5/23 bench and 6/49 unresolved. The unmatched sample came from two blinded
AI reviews with adjudication. Unresolved cases remain separate.

Paired game bootstrap (2,000 draws, seed 12027, pooled rate differences in
percentage points against calibrated confidence) gave recall +2.58
[-1.09, +5.35], precision +10.88 [+6.05, +14.97], small 179 to 263 of 438
(+19.18 [+13.16, +25.06]), crowded 258 to 282 of 547 (+4.39 [+0.19, +8.16]).
Boundary retention is unmeasured. Fourteen games gained recall, two lost.
OKC vs SAS fell from 177 to 126 of 232, including 18 to 12 of 34 crowded.
The local sheet includes rejected dark uniforms in that game. This is a
visual clue, not causal evidence. The pooled subgroup checks hide this loss.


## Reproduction checks

Two CPU replays agreed on all count/rate fields and paired intervals.
The final run took 35.77 s including validation and scoring. Feature extraction
and four scores cost 6.70 s for calibration (14.96 ms/image, 0.65 ms/candidate)
and 0.64 s for development. This excludes image reads, matching and detector
cost. The earlier strip study measured about 408 ms/image extra for detection.
No GPU inference or memory profiling was performed. No production defaults changed.

The prior ball audit was reconciled separately by passing the original 630
hash-verified crop outputs through the CPU adapter at .35. Game TP/positive
counts were 127/489, 23/67 and 24/70, with 43, 0 and 2 false positives.
The 46 partial observations had zero hits. Mean-side bins ending at 20, 30,
40, 60 and 640 px reproduced 0/14, 81/208, 73/204, 20/144 and 0/56.
Four absent crops cannot establish a negative rate. No ball settings varied.
