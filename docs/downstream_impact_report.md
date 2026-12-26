# 4.2B | Does better ball detection improve possession?

**Keep the cascade.** In the only scored control interval, recovered player
tracks plus the cached cascade yielded 19 correct physical confirmations.
Every standalone YOLOX variant yielded zero. The most promising intervention
is to recover missing ball evidence during possession while rejecting
distractors. No replacement detector has demonstrated that improvement.

## Scope and scoring

Replayed court_02 frames 416-1015 (600 frames, 60 fps, native 2880 by
1800) using presentation timestamps. Frames before 588 calibrate. The
evaluation segment contains 217 ball points and 219 labeled possession
frames (60 A#2 control, 50 free, 109 official). The denominators differ.
All positives are one interval, 610-669. Seventeen positives have
approximate labels. The reference torso point repeats across this
interval. A second box reference permits a geometric cross-check.

The clips were used for previous development. Reference provenance does
not establish independent human adjudication. The source digest differs
from all four Studio recordings. Game 2 remained excluded. Do not use
frame-level confidence intervals as if there were 60 independent plays.

Count a localization hit within 16 native pixels. Missing positions have
no localization error assigned. Position labels do not provide verified
negatives for estimating full detector precision. Wrong possession includes
incorrect controller and false player control on free or official frames.
Exact means confirmed physical controller matched to the label, excluding
grace. The CSV f1 field measures binary control, not exact identity.
jersey_exact includes grace and should not be read as confirmed-only.

## Fresh detector comparison

The three models used the same historical 640 square specialist window
at (1130,252), one top detection per frame. Use frozen1 and deep1 from the
prior depth comparison, trained on Games 3 and 4. Keep the time/chest
association fixed. Calibrate original confidence by maximizing point hits
minus misplacements on the prefix with ties favoring higher confidence.
The selected threshold was 0.40. Reset gap_ca and possession at the split.
The cached cascade is a separate reference system with different upstream
processing. Its difference cannot be attributed to weights alone.

| Stream | Raw hits / misplaced | Reconstructed hits / misplaced | Recovered track correct / wrong |
|---|---:|---:|---:|
| Original 0.35 | 82 / 0 | 88 / 0 | 0 / 0 |
| Original 0.40 | 77 / 0 | 83 / 0 | 0 / 0 |
| Frozen 0.35 | 87 / 9 | 90 / 13 | 0 / 1 |
| Deep 0.35 | 98 / 91 | 82 / 66 | 0 / 3 |
| Cached cascade | separate cache | 156 / 1 | 19 / 3 |

During control, all three standalone models scored 0/60 at 0.01, 0.05,
0.19 and 0.35. At 0.35 the deeper fit selected 39 misplaced locations.
Inspect frames 626, 645 and 669 in failures.png. The net and a nearby
person attracted detections. The cascade had 27/60 positions within
tolerance and a 33-frame gap. All 33 missing frames also lacked a matching
legacy player box.

Sequential 600-frame inference loops took 29.00, 13.52 and 13.65 seconds
respectively, excluding decode, model loading and reconstruction. The first
run included cold startup. No comparative speed claim. Peak PyTorch
allocation was 839.5 MiB and reservation 846 MiB. Separate CPU analysis
including plots took about 12 seconds and peaked at 250 MiB working set.
No end-to-end live throughput or total GPU-process RAM estimate.

## Paired interventions

| Input | Correct / 60 | Wrong across 219 |
|---|---:|---:|
| Legacy tracks and cascade | 16 | 0 |
| Replace labeled ball positions | 18 | 16 |
| Insert approximate reference player | 17 | 0 |
| Replace both | 46 | 8 |
| Recovered tracks and cascade | 19 | 3 |
| Recovered and replace labeled ball positions | 53 | 13 |
| Recovered and fill only missing labeled positions | 50 | 13 |
| Recovered and fill only missing control positions | 50 | 3 |

The original four rows reproduce possession_03. The interaction is
46 - 18 - 17 + 16 = 27 correct frames. The player oracle inserts a
subject only during control and changes reference matching. Ball references
mark observations accepted with zero variance. These are partial diagnostic
interventions, not attainable performance bounds. Filling only the 33 control
gaps uses the answer to choose the intervention. Filling all 60 labeled
gaps adds ten wrong confirmations. Reference positions alone cannot solve
release or official interference.

A#2 matched at IoU >= 0.50 on 20 legacy and 60 recovered frames. The
recovered offline ID was A#2 on 60 frames, the live ID on one. Using live
IDs still gave 19 correct physical confirmations. Do not infer live jersey
accuracy from offline stitching. In the legacy ball oracle, switching chest
to velocity association reduced wrong confirmations from 16 to 1 with 18
correct. On both reference streams velocity lost six correct confirmations
while reducing wrong calls from eight to one. No policy change.

## Synthetic stress and evidence limits

For each condition, perturb the same reference interval after reconstruction
with ten seeds. Keep the scoring identity fixed. At 18 perturbed frames,
mean correct / wrong counts were 31.2 / 8 random gaps, 29.9 / 8 block gaps,
17.7 / 8 random distractors, 29.9 / 24 stationary distractors, 29.9 / 11.9
missing player, 29.9 / 21.3 ID changes and 46 / 8 team flips. The last
reduced team-correct calls to 30.7. At 25 px Gaussian noise per axis the
mean was 33.7 / 8.1. Seed variation describes simulations only.

A separate frozen Milestone A replay on a different recording had 12
reference attempts and seven rebounds with zero confirmed predictions.
Three review suggestions matched two primary or three secondary shot
intervals. No outcome accuracy is defined. These were masked visual
reviews without human adjudication. No aligned event references exist for
this control interval and no continuous possession reference exists for
that event benchmark. A reference-possession event replay and claims about
box-score improvement would be unsupported.

## Priority and stopping point

1. Highest leverage on the recovered stream is control-phase ball continuity.
2. Incorrect associations during free and official intervals constrain the gain.
3. Online jersey identity remains weak even with matched physical tracks.

**Only next milestone:** validate recovery of missing ball positions on the
existing cascade with recovered tracks, before any further training. Use
continuous held-out control and non-control intervals, compare exact
confirmations, wrong calls and delay. Leave the acceptance trade-off open.

## Reproduce

Start at the repository root with the private caches, labels, reviewed
ball-v2 and fold checkpoints in place. Use the CUDA environment from the
depth pilot with PyAV available, then the regular project environment
with PyArrow, PyAV, Pillow and Arial. The second command reuses the first
command's saved CSVs. Both overwrite their own local results.

    python -m evaluation.impact_cuda
    python -m evaluation.downstream
    python -m unittest tests.test_downstream tests.test_impact_noise

See runs/impact for the paired CSVs, error_sensitivity.csv (320 trials
and one clean run), impact.png, failures.png and ledger.json. For the
separate archived event benchmark run from the repository with the
external milestone-a directory supplied as M, once for each reference.

    python -m evaluation.event_replay "$M/frozen/run/events/events.json" "$M/primary.json" runs/impact/primary.json
    python -m evaluation.event_replay "$M/frozen/run/events/events.json" "$M/second.json" runs/impact/second.json

No training, production algorithm edits or test-game evaluation.
