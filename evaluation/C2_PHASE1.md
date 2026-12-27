# C.2 Phase 1 | Recoverable player and basketball detections

Baseline b51fd45. Diagnostic only. No trained weights, labels or production
settings changed. Use the C.1 calibration data for players and the ball-v2
development data for basketball. These populations do not measure performance
on untouched games. Counts are observations, not unique people or possessions.

## Player evidence

448 sampled images from 16 games, 3,881 labeled players. Matching is one to one
at IoU 0.50. Full view matched 2,826 with 67.24% player precision. Two crops
plus full matched 3,341 with 32.24% precision (789 officials and 6,234
unmatched proposals). Size/crowding calibration matched 3,009 at 67.44%.
The earlier 3,389 union counts existing matches. It is not the oracle ceiling.

| Candidate set | Maximum player matches | Recall |
|---|---:|---:|
| Reassign calibrated and two-crop boxes | 3,467 | 89.33% |
| Reassign two-crop and full-frame boxes down to 0.01 | 3,674 | 94.67% |
| Raw full-frame geometry before filtering | 3,793 | 97.73% |

Use maximum-cardinality matching against players only, deduplicating identical
native coordinates rounded to four decimal places for the pooled sets. Nearby
boxes can still describe one physical player. These optimistic ceilings ignore
precision and use labels unavailable during inference. The first pool falls
26 matches short of 3,493. The wider pool has 181 matches of headroom.

### Blind audit of the 6,234 unmatched proposals

Seed 12027. Draw 240 without replacement, mix in 60 references missed by both
methods and shuffle. Two AI reviews of native-source context windows saw only
numbered yellow targets. No confidence, method or source group was shown.
Both reviews agreed on 211/240 proposals before adjudication. Disagreements
default to ambiguous. Recheck player-like boxes against larger scenes and
published boxes. Override to duplicate when the unmatched box overlaps a
reference at IoU >= 0.50. No edits to published ground truth.

| Category | Sample | Share | Approx. 95% Wilson interval |
|---|---:|---:|---:|
| Spectator | 160 | 66.7% | 60.5-72.3% |
| Likely bench player | 23 | 9.6% | 6.5-14.0% |
| Official | 0 | 0.0% | 0-1.6% |
| Apparent unannotated player | 1 | 0.4% | 0.1-2.3% |
| Poor player localization | 2 | 0.8% | 0.2-3.0% |
| Background or graphic | 2 | 0.8% | 0.2-3.0% |
| Ambiguous, including staff and partial people | 49 | 20.4% | 15.8-26.0% |
| Duplicate criterion | 3 | 1.3% | 0.4-3.6% |

Prefer the exact duplicate count of 12/6,234 (0.19%) over this sample estimate.
The review covered all 16 games. Intervals describe proposal sampling within
this pool, not reviewer error or generalization across games. Similar reviewers
can share biases. The apparent omitted player is not verified for relabeling.

### What each opportunity can buy

Keeping all 3,341 matches requires removing at least 5,396 of the 10,364
proposals to restore 67.24% baseline precision. At the sample point estimates,
perfect rejection of spectators alone yields 53.82% precision, bench alone
34.21%, both 59.55%, both plus the 789 known officials about 69.3%.
These are conditional scenarios assuming zero player losses. Rejection alone
adds zero matches. Removing all 12 duplicates would yield only 32.27%.
The previous hard NMS 0.60 recovered just seven matches. Avoid another NMS
sweep. Do not apply a hard court-boundary veto to inbounding players.

For the 492 missed by both, original full-frame diagnostic gates give 266
objectness, 36 joint confidence, 88 assignment competition, 76 localization,
13 NMS, 8 class, 2 no near proposal and 3 matched by the original baseline.
These are mutually exclusive full-view explanations, not causal assignments
for the cropped detector. 129 were small, 232 crowded and 33 both. The low-score
pool alone supplied qualifying overlap for 203, the crop set alone for 12,
both for 93 and neither for 184. Overlap does not imply a unique available box.
The crop set had a best overlap between 0.30 and 0.50 for 154 misses.
In the 60 sampled misses, a single follow-up visual pass found at least 27
with visible interference from another player. This cannot isolate cause.
Earlier paired resolution probes found only 8 native-only versus 6 reduced-only
hits in 144 misses. No evidence yet justifies training as the first remedy.

## Basketball evidence

Replayed all 630 reviewed 640-pixel development crops after verifying model,
dataset and image hashes and row order. Three games contributed 489, 67 and 70
positive observations. At 0.35 they produced 127, 23 and 24 hits. There were
only four absent examples. Positive crops were selected using annotations,
so this is conditional localization and detection, not full-frame search.

| Score | Hits | FP | Misses | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| 0.35 | 174 | 45 | 452 | 79.45% | 27.80% |
| 0.05 | 240 | 110 | 386 | 68.57% | 38.34% |

At 0.35 the disjoint gates were 47 geometry, 389 objectness, 12 joint score,
zero class veto and four ranking. Dropping objectness recovered 273 total
at 43.33% precision. The prior 0.01-spaced sweep's highest recall at >=80%
precision was 165/626 at 0.42. Archived pooled frozen and deeper fine-tuning
folds at 0.35 produced 179/49 and 206/62 hits/false positives respectively.
Both lost precision. These archived trials were not retrained here.

| IoU | Any valid box | Ball ranked first | Eligible at 0.35 | Actual |
|---|---:|---:|---:|---:|
| 0.30 | 622 | 600 | 206 | 201 |
| 0.50 | 579 | 560 | 178 | 174 |
| 0.75 | 336 | 332 | 142 | 136 |

Ignoring score cutoffs, perfect top-1/5/10/25/50/100 selection would hit
313/349/403/472/500/529. The 75% goal needs 470. At top 25 even the oracle
has only two spare hits. Choosing a larger candidate pool does not establish
precision. At fixed 0.35 reranking alone can recover at most four hits.

All 46 partially visible balls were missed. By mean reference box side in
crop pixels, hits were 0/14 at <=20, 81/208 at (20,30], 73/204 at (30,40],
20/144 at (40,60] and 0/56 above 60. The extreme bins still contained
8 and 52 ball-ranked qualifying candidates respectively. Size may be
confounded by game, visibility, blur or annotation diameter.

A single blinded visual review of 72 random misses (seed 5843) saw 35 with
blur, 37 with obstruction or hand contact and three with overlay interference.
Cues overlap. Among 45 false positives, 36 appeared near the actual ball,
five on orange fixtures and four on body regions. Three fixture errors recurred
within 3.3 pixels. All 45 were on positive images and 33 had centre error
<=12 pixels. They remain errors under the original IoU criterion. Even if
all 36 near-ball boxes were repaired, recall would reach only 210/626.
Do not infer an absent-ball false alarm rate from four examples.

The separate archived court_02 unified_03 trajectory replay had 148 raw
positions on 217 evaluation labels and 157 positions after reconstruction
(156 within tolerance and one misplaced). The nine extra positions are
not detector hits. The sparse crop audit has no candidate track IDs, and the
older replay cannot establish the current detector's association error rate.

## Ranked decisions for review

1. Replay court and role evidence on the wide player pool. First test whether
   it separates bench and spectators without dropping small, crowded or
   inbounding players. Compare against calibrated and raw baselines on
   development games. Reject if there is no recall gain at baseline precision.
2. For balls, test controlled scale and box fit on identical observations,
   including the two extreme size bins. Keep IoU and centre metrics separate.
   Reject a scale change if it helps only one game or merely shifts errors.
3. Only after measuring candidate quality, test temporal selection on
   independently labeled continuous sequences with real absences and fixed
   distractors. Measure false tracks, gaps and wrong associations separately.
   Reconsider training only if measured candidate coverage is inadequate.

## Reproduction

From the repo root after running the C.1 diagnostics, use
`python -m evaluation.c2_audit prepare SCALE_RUN CONFIDENCE_RUN NEW_LOCAL_DIR`.
Supply the matching calibration run directories. Keep key.json hidden until
review is complete. Save one letter per tile in order in two private text files
(S spectator, B bench, R official, P player, L localization, F background,
U uncertain). Adjudications are a JSON mapping of tile index strings to codes.
Run `python -m evaluation.c2_audit review LOCAL_DIR FIRST SECOND OVERRIDES`.
Use `python -m evaluation.c2_audit ball` in the local PyTorch environment
with the pinned ball-v2 files. Visual labels are private. No new inference,
optimization or training is part of these commands.
