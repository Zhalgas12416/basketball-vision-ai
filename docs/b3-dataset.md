# B.3 Phase 3 | Native basketball pilot

Build a replayable COCO training pilot from frozen, development-only
Studio sessions and accepted box edits. Compare crop placement by containment
and centre bias, audit repeated footage and ambiguous negatives, then verify
pixel and box round trips. Stop before training. No production changes.

## Rebuild locally

Run `python -m evaluation.ball_dataset ball-v1` from the repository root.
Use a new version name for replay. Existing exports cannot be overwritten.
The local runs directory must contain the original Studio sessions,
studio_eval/split.json and arrays, b3/queue.json, b3/reviews.json and
b3/crop_review.json. Keep these inputs, audit files and datasets private.
Preserve the frozen split and original frame cache alongside the export.

The private crop review is a JSON object. Its quarantine array lists full
native frame SHA-256 strings tied to the v1 crop policy. Its negatives array
contains objects with array_sha256, integer xy crop origin, reason and
reviewer. Reassess these decisions if the crop policy or reviews change.
Use the same source checkout and OpenCV/NumPy versions for byte replay.

Under runs/datasets/VERSION, train2017 contains lossless 640 square crops.
annotations/instances_train2017.json uses category 1 and pixel xywh.
manifest.json binds input hashes, provenance, exclusions, duplicate pairs,
placement diagnostics and PNG hashes. Row indices are zero-based positions
in the frozen CSV. COCO IDs equal row plus one. Add the stored xy offset
to a local pixel to recover its native location. No resizing or padding.

## Label policy

- Review visible and partial balls using tight visible bounds, including
  attributable blur. Exclude indeterminate edges or guessed hidden extent.
  Keep human corrections even when the original centre click differs.
  Existing assisted accepts have no separate blur-quality grade.
- Exclude unresolved, rejected, uncertain or fully occluded observations.
  Never infer a negative from a missed detection.
- Use an absent frame only after checking the exact patch for visible balls.
  Store the reviewer separately. A model can nominate a patch for inspection.
- Quarantine suspected additional balls until all visible instances are
  boxed or the crop excludes the extras. The v1 exporter supports one
  reviewed positive per image. Secondary-candidate screening is incomplete.

## Local experiment ledger

1. Reconciled 1,635 native 1920 by 1080 observations from four recording
   hashes against original sessions. Training eligibility covers 975 rows
   from two games. Preserve validation (200) and test (460) for point
   evaluation only. No held-out images enter the package. Test performance
   has previously been inspected. Require a fresh game for final claims.
2. All 599 decisions saved. 596 accepted and three uncertain. Screened 216
   absent labels, including 46 detector-nominated candidates. Rejected
   the preliminary export after spotting a likely spare ball under a
   portable clock. Of 98 positive crops with a distant detector candidate,
   visually screened the strongest such region per crop and quarantined
   40 possible second balls or ambiguous scenes. These flags are provisional.
   The four retained negatives have human absence labels and assistant
   visual patch checks, without a second independent human patch review.
3. Final 560 distinct PNGs from 31 clips. 513 visible, 43 partial and four
   background crops. 67 positives from one game and 489 from the other.
   One original click outside the accepted box. No automatic correction.
4. Six fixed tiles at x = 0, 640, 1280 and y = 0, 440 fully contain
   528/556 boxes. Centred and deterministic offset crops retain 556/556.
   The central half in both axes contains 495 versus 190 centres respectively.
   Use deterministic offsets to reduce centring bias. No accuracy claim.
5. Across all frames, 13 exact repeats and 2,660 near pairs. No split
   crossing flagged. Near means at most four changed horizontal hash bits
   of 64 and mean absolute grayscale difference at most two on a 32 by 18
   thumbnail. This heuristic can miss re-encodes and alternate views.
   Retain 117 within-pilot near pairs. Median ball displacement 80.5 pixels,
   one pair within two pixels. Treat clips and games as correlated groups.
6. Reloaded all crops and inverted each annotation. 204,799,538 bytes.
   Two builds produced identical manifests and PNG hashes. 443 tests passed. No inference, tuning or training performed.

## Before training

Expand reviewed negatives and add different venues and lighting. Check
recording identities for alternate edits of the same game. Collect separate
blind validation boxes for checkpoint selection and fresh test boxes for
mAP. Keep held-out point annotations unchanged. A pilot with four negatives
and 88 percent of positives from one game cannot establish generalization.

## Three-game revision

The user selected three development games. The original pilot remains
frozen. Run `python -m evaluation.three_game prepare` once to create a
separate local queue and split plan in runs/b3_game3. Open Annotation
Studio and choose Review Game 3 boxes. Review all 70 proposals (38 detector,
30 circle, two radial). The 114 absent and 16 occluded rows are excluded.
After review, check for secondary balls before using the new crops.
Run `python -m evaluation.three_game export` to produce ball-v2. In each
fold restrict images and annotations by source using the manifest.
Rotate one validation game at a time across Games 1, 3 and 4. Use all
three together only for the final fit after model selection. Game 2
remains reserved. This plan does not execute training.
