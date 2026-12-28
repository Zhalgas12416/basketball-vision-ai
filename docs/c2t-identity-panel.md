# C.2T | Blinded identity-reader pilot (evaluation only)

This work isolates recognition from temporal identity stitching. The existing
continuous-development cache returned 80 numbers from 65,266 dark/light CPU
reader calls (0.12%, not an accuracy estimate). Of 1,269 team-eligible track
segments, 1,241 had no returned number; only three were supported. Reducing
the vote threshold cannot recover numbers that were never read.

## Frozen diagnostic

The sampler uses **only** the frozen team's boxes, native frame clocks,
temporary track IDs, active/calibration flags and prior team. It never loads
reader outputs, identities, pixels or labels. It reuses the existing
split-track definition and rejects mixed eligible teams within a segment.
Unused ambiguous rows do not become evidence. It chooses up to three largest
native boxes separated by at least 0.2 s, with frame ID as a tie breaker.
Crop height is a size proxy, not a readability prediction. One segment per
temporary track is retained through a deterministic hash ranking (seed 5729);
15 cases are drawn in each of six team/height strata (<160, 160–199, >=200 px).
Short strata are not silently backfilled; no case is replaced after review.

On the previously exposed, non-excluded development cache, 1,228 single-team
eligible segments remain after excluding 41 mixed-team segments. The panel
contains 90 distinct temporary tracks, 15 in each stratum, and 175 proposed
crops: 43 tracks with one crop, 9 with two, and 38 with three. These are
correlated fragments from one game, not independent players, and the draw
is not a random population estimate. Both the panel and its canonical JSON
SHA-256 are retained locally under ignored storage. No labels or prediction
files have been created. No real OCR result is claimed.

## Run locally

Use the project CPU runtime for selection and scoring. The following code
requires an explicitly pinned authorized cache and an unused local output
path. Do not use any excluded recording or derivative. No model or media
is needed for selection.

```powershell
python -m evaluation.identity_panel select --table "$frozenTable" --sha256 "$cachePin" --out "runs/c2t/panel.json"
python -m pytest -q tests/test_identity_panel.py
```

The output provides aggregate counts and the canonical panel hash; retain
that hash separately before opening any images. Never regenerate or modify
the panel after labels or predictions. The private panel contains source
frame IDs and boxes; do not commit or publish it.

### Future paired reader comparison

A human reviewer (not shown either reader's results) must assess each
selected crop as complete readable number, partial number, or unreadable.
If a track contains different people, mark the whole case invalid with
a reason, not a replacement. No guessed digits for partial views.
Use exact native frame IDs and timestamps from the authorized matching video,
verify recording hash and crop alignment. Keep private crops local.
Use the currently frozen template baseline's bright-on-dark then guarded
light-uniform fallback on the whole player crop; compare the existing local
4-bit SmolVLM2, native single-tile on its existing torso ROI. Apply both readers
to the same selected observations, once, with fixed settings and no
additional threshold sweep. This compares conditional read quality rather
than historical scheduler frequency. Invalid output must be treated as
abstention with a separate raw-response log; don't coerce it into a number.
No GPU inference in the cloud or concurrent model loading; run sequentially
on the local 8 GB device. Source access, labels, reader versions and model
asset provenance must be verified before inference.

Reference JSON requires a nonempty independent reviewer, the separately
retained panel SHA and one entry per case:
```json
{"panel_sha256":"<pin>","reviewer":"<reviewer>",
 "cases":{"<case>":{"status":"ok","crops":{
   "<crop>":{"state":"readable","number":"12"},
   "<other-crop>":{"state":"partial","number":null}
 }}}}
```
An invalid track uses `{"status":"invalid_track","reason":"identity switch"}`.
Both prediction files must cover every crop exactly, including invalid track
cases, in the form:
```json
{"panel_sha256":"<pin>","predictions":{"<crop>":"12","<other-crop>":null}}
```
Both reference and predictions must be frozen independently before scoring.
Canonical numbers are 0, 00, or 1–99 as strings; malformed strings reject
the file rather than silently count as valid. Partial/unreadable labels must
have a null number. Conflicting complete numbers in a purportedly continuous
track reject the reference. Preserve the source-specific reviewer and raw
model evidence separately. Scoring uses no images.

```powershell
python -m evaluation.identity_panel score --panel runs/c2t/panel.json --panel-sha256 "$panelPin" --reference "$refs" --baseline "$baseline" --candidate "$candidate"
```

Report crop-level exact readings, wrong readings and unsupported outputs;
separately report segment-level **review** candidates (at least two equal
nonempty reads and no alternative; not confirmed identity), unsupported
reviews, abstentions and paired gains/losses. On fully unreadable/partial
segments a jersey claim is unsupported even if coincidentally correct.
These review candidates never enter the production FSM, tracking association
or statistics.

Before considering further work, require at least 30 readable segments and
30 fully nonreadable/partial segments, including at least 15 with two
independently readable crops. Require net >=6 additional exact readable
segment reviews, zero new wrong or unsupported reviews, and no decline in
review precision. If the fixed draw lacks these denominators, report the
diagnostic as insufficient; do not change its sampling or label criteria.
A passed pilot allows larger independent validation, not deployment or
claimed generalization. This is separate from C.2Q and does not change the
frozen detector model, role policy, production code or existing C.2S logic.

## Tests

Synthetic panel/score tests (17) pass, including deterministic sampling, no
OCR selection dependence, mixed-team rejection, duplicate/missing keys,
panel pin mismatch, malformed output, conflicting reads and safety gates.
Full offline CPU regression: 636 tests and 244 subtests passed, four training
environment checks skipped. The actual metadata-only selector ran
successfully; no source video, crops, inference, model files or labels used.

## Local blinded review and reader tools (optional)

After confirming source-use permission, prepare the review package from the
**exact** matching recording (never the excluded source/derivatives). The
tool checks the independent panel pin and source SHA-256 before opening the
video, verifies native frame IDs and timestamps, writes only native player
crops into a new local ignored directory, and records per-crop hashes.
No images are sent to a service. Open the generated review.html locally.
The page has no network dependencies and contains no model predictions.
Each case must be explicitly saved; export a local draft to resume later,
or a complete reference once all cases are reviewed. The scorer rejects
files marked as drafts. This is a human annotation tool, not automatic truth.

```powershell
python -m evaluation.identity_review --panel runs/c2t/panel.json --panel-sha256 "$panelPin" --video "$approvedVideo" --video-sha256 "$recordingPin" --out runs/c2t/local-review
```

Only after the independent reviewer reference has been frozen, run the
readers separately, using identical verified source crops. Never expose the
prediction output to the reviewer. The candidate runner requires a local
model-tree hash, disables Hugging Face/Transformers online access, uses the
existing 4-bit single-tile load and batches of at most two, and clears CUDA
cache afterward. Do not run other GPU inference concurrently. Establish and
retain the local model hash before candidate execution. The CPU baseline
uses the frozen dark-first, light-on-abstention path on the native body crop.
The candidate uses the existing 16–46% torso fraction of the clamped native
body crop; if too small it abstains. Both consume the same original selected
observation, not the historical scheduler. The output includes raw *adapter*
returns (not the underlying VLM generated tokens/logits), invalid returns,
valid prediction mapping, and timing. Keep both output JSONs private.

```powershell
python -m evaluation.identity_readers --mode baseline --panel runs/c2t/panel.json --panel-sha256 "$panelPin" --receipt runs/c2t/local-review/receipt.json --crops runs/c2t/local-review --video-sha256 "$recordingPin" --out runs/c2t/baseline.json
python -m evaluation.identity_readers --print-model-pin "$localSmolVLM2"
python -m evaluation.identity_readers --mode candidate --panel runs/c2t/panel.json --panel-sha256 "$panelPin" --receipt runs/c2t/local-review/receipt.json --crops runs/c2t/local-review --video-sha256 "$recordingPin" --model "$localSmolVLM2" --model-sha256 "$modelPin" --out runs/c2t/candidate.json
```

The local reviewer and reader pipeline has been exercised on synthetic images
only, including exact crop dimensions, timestamp mismatch, missing frames,
malformed labels, image receipt tampering, path escapes,
batch cap, actual CPU template invocation and simulated candidate outputs.
No real footage, SmolVLM2 model, or CUDA inference was used in those tests.

The combined focused suite now has 31 passing tests; the full offline CPU suite has 650 passes, 244 subtests and four training-environment skips. The actual legacy CPU reader ran against two synthetic crops and abstained on both. The candidate path was tested with injected synthetic outputs, not the actual model.
