# C.2AK — exact crop completeness review for precision repair

C.2AJ's authentic YOLOX-S one-fold treatment improved original held-game
recall to 245/489, but made 260 false alarms on original positives plus
verified negatives. At unchanged hit count, 80% precision requires at most
61 false positives: remove at least 199 (76.5%). The incomplete-positive
mask deliberately ignored unassigned objectness in positive crops; using
standard full-background supervision is unsafe without reviewing every
physical ball in that exact crop.

Prepare a small, source-locked pilot only from the prior training games
1/3, never held Game 4. All 17 old partials, 10 old visible per source
(20, fixed SHA ranking seed 5729), and all 20 newly accepted positives
from those sources: 57 exact native 640px crops, 25 partial, 32 visible.
Use C.2AJ's exact pinned data loader; no detector inference or source
video decode. User sees the known positive box and **entire** crop.
Single-confirmed means correct existing box and no other visible physical
ball, including spares, anywhere in that crop. Extra/incorrect or
uncertain are excluded, never negative. The native image and panel pins
are verified and each decision saved explicitly. No original label
rewritten or output promoted to training.

After human review, a later separately approved matched experiment could
compare full-background objectness versus the mask, on **identical**
certified positives and same 15 verified ball-free patches, fixed held
game, identical initial weights, update count, and precomputed common
sampling sequence with independent RNG streams. This isolates the
supervision policy, rather than conflating it with a larger positive
pool or architecture. Do not claim selection-independent generalization.
Stop if there are insufficient verified complete positives of either
state/source. No optimizer or new model experiment in this PR.

Two synthetic focused tests passed, all 57 real image pins verified,
first/last review GUI smoke passed without recording decisions.

```
python -m evaluation.complete_crop_review prepare --base BASE --out NEW_FOLDER
python -m evaluation.complete_crop_review check --folder NEW_FOLDER --panel-sha256 PIN
python -m evaluation.complete_crop_review review --folder NEW_FOLDER --panel-sha256 PIN
python -m evaluation.complete_crop_review summarize --folder NEW_FOLDER --panel-sha256 PIN --out NEW_SUMMARY
```
