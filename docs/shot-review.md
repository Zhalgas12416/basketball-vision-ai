# Five-minute shot review pilot

This offline experiment is separate from the production event engine.
Run from the project root with the frozen Milestone A directory as M
and the masked source as VIDEO. The camera cache has per-frame rim boxes
computed by the existing moving camera registration from manual anchors.
The experiment requires this calibration. To rebuild the camera file
use python -m geometry.moving_camera with the source, anchor JSON, a
fresh camera path and --start 195 --end 495. The strict benchmark
checker expects the original locked camera file.

    python -m experiments.shot_review "$VIDEO" "$M/frozen/camera.parquet" runs/shot_review_new
    python -m evaluation.shot_review_check "$M" runs/shot_review_new
    python -m unittest tests.test_shot_review

Run into a new directory. Open shot_review.html for a standalone review
or review.html next to the MP4s. Decisions are held in memory until
exported as JSON. A accepts, R rejects and U marks uncertainty. The
CSV start and end are observed flight evidence, not release and contact.
The displayed timestamp marks the last supported descent sample. Each
silent clip includes 2.5 seconds before and 1.5 after that sample.

## Method and limitations

Decode the masked source at native resolution and verify presentation
times against geometry. Near the rim, extract compact red-dominant blobs.
Divide displacements from the rim center by apparent rim width. Filter
persistent positions over a centered window. Fit short parabolic arcs
in image space with a linear horizontal component. The acceleration
hypotheses are in projected rim widths per second squared. No 3D height
is inferred. Require at least seven supporting frames, reject outward
motion away from the target, and suppress duplicate descents within
1.1 seconds by support and vertical drop. This may merge rapid putbacks.
The scan reads no player identity, possession, scoreboard or labels.

## Development results

9,000 frames from 195 to 495 seconds at 30 fps. Usable registered rim
on 5,589 frames. Two runs emitted identical event records. The second
took 20.8 seconds to scan and 37.8 seconds including clips and export,
excluding precomputed camera registration. All ten clips decoded.

| Primary interval overlap | Proposed | Matched | Unmatched | Missed | F1 |
|---|---:|---:|---:|---:|---:|
| Frozen, including review | 3 | 2 | 1 | 10 | 0.267 |
| Pilot, including review | 10 | 10 | 0 | 2 | 0.909 |

The second review matched 3 of 3 baseline and 10 of 10 pilot proposals.
References are two visual reads of the same footage without independent
human adjudication. Ordered one-to-one overlap uses evidence bounds,
never padded clip lengths. The two missed primary intervals start at
358.9 and 388.3 seconds. Respectively four and zero moving candidates
survived within them. No outcomes, credits or confirmed stats generated.

The first prototype matched 9 with two unmatched alerts. Outward-motion
and duplicate suppression were adjusted after inspecting this game.
This benchmark is development evidence only. Color thresholds, rim
visibility and camera motion limit transfer. Freeze the candidate before
evaluating another game.
