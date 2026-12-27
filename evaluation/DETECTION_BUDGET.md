# C.1 player detection diagnostic

Run `python main.py evaluate --diagnostic detection-budget` from the repository
root with the same local archive and weights used by `python main.py evaluate`.
The ordinary regression stays unchanged. No model training or policy selection
takes place. These games have already been inspected.

## Denominators and cache

Use the locked final E-BARD split and exclude each game's first two numeric
frame IDs, exactly as in the team replay. Each unit is an annotated player
in one image, not an individual person across time. Use archived one-to-one
matching against both players and referees at IoU 0.50 for baseline recall.

The OpenCV CPU forward pass yields 8,400 rows of 85 float32 values per image.
Save the raw tensor before decoding. In the local output directory under
`detection_budget/<key>/`, retain each array with its SHA-256 checksum.
The key covers the archive, proposal cache, detector, adapter source and
runtime versions. Each replay checks decoded player counts, box coordinates
(within 0.0001 source pixels), scores (within 0.000001) and reference indices.
A mismatch stops the run. Individual frames can be resumed after interruption.
Allow about 3 GB for the raw arrays.

## How to read observations.csv and budget.json

For each missed reference, record the first applicable explanation below.
An eligible box has IoU at least 0.50 with the reference and valid clipped sides
of at least one pixel.

1. Assignment competition. A surviving box qualifies but the matcher did not
   pair it with this reference.
2. NMS. A qualifying person box passed the score test but none survived.
3. Joint confidence. A qualifying person box had objectness at least 0.50
   but no qualifying person had objectness times person probability at least 0.50.
4. Objectness. All qualifying top-class person boxes had objectness below 0.50.
5. Class. Qualifying boxes exist but none ranked person first.
6. Localization. The best raw IoU was at least 0.30 and below 0.50.
7. No near box. Every valid raw candidate had IoU below 0.30.

These are decoder stages, not causal explanations of the underlying image.
Overlapping flags retain alternative explanations. Crowd overlap uses maximum
IoU with another player or referee. Small means under 64 pixels tall at network
input. Neither measures actual visibility. Score quantiles are p10, p50 and p90.

For each IoU cutoff compute maximum-cardinality bipartite matching between
players and distinct candidate indices per image. The geometry oracle ignores
all scores and classes, including meaningless low-score boxes. Later stages
require a person class win, then sufficient objectness, then sufficient joint
confidence, then NMS survival. Oracle matching excludes referees and can
reassign boxes. Its ceiling cannot be read as expected production recall.

## Paired resolution diagnostic

Draw 144 misses without replacement using seed 731. Use the annotated centre
to locate a native 640-pixel square, clamped inside the image. Compare with
that same square shrunk by the production full-frame scale and resized back.
Count target overlaps at IoU 0.50 after standard decoding. The test isolates
loss of detail at fixed crop geometry. It does not isolate context or object
scale changes relative to full-frame detection. It uses privileged locations
and does not measure precision. Review the numbered sheets for obstruction.
Keep all sheets and review notes local. The report folder's complete.json
marks a successful run.

## Frozen result at baseline 7ac81a8

All 1,008 scored frames reproduced the archived detections. Of 8,584 player
references, 6,267 matched and 2,317 were missed. Exclusive counts were
1,097 objectness, 643 joint confidence, 241 assignment competition,
234 localization, 77 NMS, 17 class and 8 no near box.

| Minimum IoU | Geometry | Person first | Objectness >= 0.50 | Joint score >= 0.50 | After NMS |
|---|---:|---:|---:|---:|---:|
| 0.30 | 8576 | 8573 | 7673 | 6995 | 6406 |
| 0.50 | 8342 | 8325 | 7224 | 6577 | 6270 |
| 0.75 | 6998 | 6961 | 5995 | 5525 | 5244 |

NMS reduces the IoU 0.50 oracle by 307 distinct matches. Only 77 missed
references lost every qualifying box to suppression. Another 241 had a
qualifying survivor, often shared with another player. Reassigning survivors
alone can recover at most three net matches. All 17 class misses also lacked
a qualifying box with objectness >= 0.50. No miss was recoverable through
removing only the class veto with the joint score fixed.

Overlapping observations include 742 misses among 1,300 crowded references
and 539 among 972 small references. Of the misses, 112 met both criteria and
386 were both crowded and confidence-blocked. The paired probe found 78
targets in both conditions, 8 only at native detail, 6 only after degradation
and 52 in neither. A single visual review of this sample found 50 obvious
obstructions, 43 uncertain and 51 without clear obstruction. No independent
visibility labels were available. These are descriptive associations.

A 90% result needs 7,726 matches. With the current joint threshold even
perfect pre-NMS selection falls short by 1,149. Prioritize confidence
diagnostics on development games after review. No threshold has been selected.

## Confidence experiment

Run `python main.py evaluate --diagnostic confidence`. The experiment JSON
in `configs/confidence.json` inherits the frozen archive paths from
`multigame.json`. Eight development games provide 224 frames after the
publisher records' existing exclusions. Sixteen calibration games provide
448 frames after skipping the first two per game. The 36 previously
inspected final games are excluded from this study. No additional untouched
player-box cohort has been verified locally.

For each frame, decode at 0.01 with production greedy NMS. Filter that
ordered list to reproduce higher raw thresholds. Repeat the one-to-one
player and referee matching at IoU 0.50 after each selection. Report
player matches divided by all proposals as player precision. The separate
labeled-person precision includes referee matches. Unmatched boxes include
possible spectators, unannotated people, localization errors and duplicates.

For calibration, estimate the frequency of a player match among proposals
in each development score bin. Compare global bins, conditioning on predicted
height below 64 input pixels, conditioning on overlap of at least 0.30 IoU
with another proposal, and both features. Proposal flags use all candidates
retained at the floor. Reference flags are for reporting only. Global bins
use add-one smoothing. Conditional bins shrink toward the global rate with
20 pseudo-observations, a fixed experimental choice. Brier scores evaluate
the player-match target on the full candidate list before further filtering.

Read the pooled and per-game CSVs in the new confidence output folder.
Only complete.json indicates success. Its three selection criteria are
highest player F1, highest precision at the recall target, and highest
recall at or above baseline precision. The paired intervals resample 16
calibration games 2,000 times. They are descriptive and do not account for
threshold selection. No operating point is enabled in production.

### Calibration results from 448 frames and 3,881 players

| Filter | Player recall | Player precision | Small recall | Crowded recall | Unmatched per frame |
|---|---:|---:|---:|---:|---:|
| Raw 0.50 | 72.82% | 67.24% | 42.01% | 40.95% | 1.84 |
| Raw 0.025 | 90.18% | 8.63% | 83.11% | 65.27% | 80.76 |
| Size calibrated 0.20 | 75.93% | 68.44% | 40.64% | 44.97% | 1.73 |
| Size and crowd calibrated 0.15 | 77.53% | 67.44% | 40.87% | 47.17% | 1.94 |

The combined candidate increased matches from 2,826 to 3,009. All 16 games
gained recall. The paired 95% interval for recall change was +4.05 to +5.42
percentage points and the precision interval was -1.20 to +1.45 points.
The size-only candidate gained 121 matches with fewer unmatched boxes.
Neither improved small-player recall. Both are candidates for later validation.
A raw 0.025 threshold produced 40,557 proposals versus 4,203 at baseline.
Its recall alone does not justify adoption.
