# C.2W | Training-only hard-negative review

## Why this is next

Existing ball-v2 training data contains 626 positive crops (46 partial)
and only four verified background crops. The previous gate audit missed all
46 partial examples and showed substantial low-objectness loss. Lowering
confidence alone damaged precision. A new generic NMS or score sweep would
repeat prior work. Targeted verified backgrounds and more diverse partially
visible/blurred balls are a more defensible next data intervention.

The existing dataset exclusion ledger lists 326 rows as unverified absence
from the three approved development games (2, 114, 210 rows by source).
These are earlier absence annotations, **not** vetted native negative
patches. On the frozen, previously collected multi-view detector results,
47 had at least one proposal at 0.05, 22 at 0.15, 14 at 0.25, 12 at 0.35,
and 6 at 0.42. The 47 potential hard cases came from 15 clips. No forward
pass or source-video processing was needed for this census. Never use a
missed detection as proof of absence. The held-out game and excluded
recording are not eligible. The future C.2Q detector validation is unchanged.

## Frozen review queue

Start from the pinned ball-v2 dataset manifest, its recorded label CSV hash,
and the prior collector completion receipt/raw result hash. Admit only
development-source unverified-absence rows with a non-uncertain prior label.
Require exact row alignment. For each potential hard case, use the highest
existing proposal (>=0.05); center a 640x640 native patch on that proposal,
clamped to the frame extent, no rescaling or mosaic. Retain by descending
confidence, deterministic tie break, max four selected frames per clip
and a minimum 0.2 s separation. Then select up to 25 additional unused
no-proposal backgrounds, favoring the least represented available source,
using a fixed hashed tile/row selection and the same clip/time limits.
Freeze shuffled review order (seed 5729); do not show detector predictions,
scores, selection strata or source labels to the patch reviewer.

The queue yielded 60 unique native arrays and 60 locally verified lossless
PNG patches: 35 detector-nominated hard cases and 25 other background
candidates across 21 clips and three development games. Per source, 44 / 14 /
2 total patches (hard 29 / 5 / 1). The cohort is still imbalanced and
correlated within recordings. This is a **nomination queue**, not 60
verified negatives, a training dataset, an accuracy gain or an authorization
to fine-tune. A ball might have been overlooked in an earlier absence
annotation; any visible secondary ball or uncertainty rejects the patch.

## Local workflow

```powershell
python -m evaluation.hard_negative_queue prepare --dataset "$ballV2Manifest" --dataset-sha256 "$manifestPin" --labels "$labels" --raw "$raw" --complete "$collector" --complete-sha256 "$collectorPin" --arrays "$nativeArrays" --out runs/c2w/review
python -m pytest -q tests/test_hard_negative_queue.py
```

All source material, selected rows, hashes, patches and review decisions
stay within ignored local storage. The tool verifies full native array
hashes before exporting crops. The review page has no network dependencies;
open `runs/c2w/review/review.html` locally. Press A only for a fully checked
patch with **no visible basketball anywhere**, R for a visible ball, U for
uncertainty. It supports local draft export/restore. Complete every review
and export the separate JSON; no automatic approved negative entries exist.
Only after the independent reference is accepted, generate a distinct
overlay:

```powershell
python -m evaluation.hard_negative_queue overlay --queue runs/c2w/review/queue.json --queue-sha256 "$queuePin" --review "$humanReference" --out runs/c2w/negative-overlay.json
```

The overlay includes only explicit verified absence decisions, uses the
existing B3 crop-review negative-entry fields, and never overwrites the
original review or dataset. A new dataset version would need a separately
reviewed merge and provenance audit, duplicate exclusion, source-separated
training/validation and enough diverse positives. Do not train solely on
the proposed negatives or relabel a holdout. For a future training pilot,
require >=10 percentage-point gain in event-critical ball recall at >=80%
precision and <=5 percentage-point increase in confirmed absence alarms;
freeze hyperparameters and compare against unchanged baseline on new
games. Further modeling/training requires review; no production adoption.

## Verification

Seven focused synthetic tests passed, including development-only source
rejection, temporal spacing, input alignment, exact native crop geometry,
array integrity, HTML blinding and explicit verified-only overlay. The real
local metadata-only collector and native crop preparation ran successfully;
all 60 image hashes and canonical queue hash independently rechecked.
The full regression run was attempted, but the previously accessible
Windows PyArrow native Parquet DLL was blocked by Application Control,
causing collection errors; no new full-pass claim. The last verified full
suite at the parent C.2U commit passed 657 tests and 244 subtests with four
training-only skips. No security policy changes or workaround, no actual
training, new detector inference, model weights, or media publication.
