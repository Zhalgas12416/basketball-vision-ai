# C2BS — Portable fixed-camera static role replay

Evaluation only; no model inference, training, production integration or threshold
sweep. C2BN rejected long-lived near-far-sideline detections after C2BL's
court-only screen. C2BO reproduced the effect on disjoint midpoint frames of
the same fixed camera. The original rule used hard-coded image coordinates;
this utility moves the geometry and source identity into an explicit manifest.

## Run on existing cached detections

```
python -m evaluation.c2bs geometry.json context.json target.json replay.json --mode temporal_transfer
```

The geometry JSON must specify `source_sha` (lowercase SHA256 of the source
video), `clip_id`, `camera_id`, `raster` ([width,height] in native pixels),
`fixed_camera: true`, `reference_sha` (SHA256 of reviewed fixed-camera
calibration reference), an ordered convex `polygon` of native pixel vertices,
and `far_edge` as two adjacent polygon vertices. The camera and reference
identifiers are caller attestations, not an automated verification of camera
motion or calibration quality. Verify them before applying the tool; do not
use this on a panning, zooming or cut-containing clip.

Each cache must have matching source_sha/clip_id/camera_id/raster, plus
`rows` containing increasing native frame IDs `n`, timestamps `t` in
seconds from the same source origin, and `boxes` as [[left,top,right,bottom],
score] pairs in native coordinates. Use only baseline candidate detections,
not ground truth or proposals appended using target labels. Temporal transfer
requires disjoint frame IDs and timestamps and consistent cross-cache ordering.
In-sample mode requires identical rows and is a diagnostic only. The output
preserves original detections and adds lists of original indices `court`
and `static`, per-box reasons, source and input file hashes. It refuses to
overwrite an existing output. Geometry and cache identity can be checked
for consistency but not independently authenticated without the actual source.

A footpoint within half a box height of the court is retained in the court
stage. A court-kept candidate near the far-sideline line (signed inward
perpendicular distance <= half box height) is removed only if its location
recurs in at least 10 distinct context frames spanning at least 12 seconds,
with IoU >= .5, footpoint displacement <= .25 of the smaller height, and
height ratio >= .75. Context remains fixed. This is noncausal offline
screening, not identity tracking or a guarantee a static person is a
non-player. Never apply to the ball.

## Verification

`pytest tests/test_c2bs.py` runs synthetic tests; with C2BS_REPLAY_ROOT set to
the parent folder containing the sealed C2BL/BN/BO runs, it also checks exact
SHA256 pins and every retained index on the original 25 context and 24
disjoint target frames. The local opt-in replay passed all 23 tests. On those
49 exposed same-camera frames the old indices are reproduced exactly:
court/static 437/310 and 418/296 detections, respectively. The corresponding
previous C2BN counts 222 TP / 88 FP / 28 FN and C2BO 212 TP / 84 FP / 28 FN are
unchanged by construction; no new accuracy or independent venue validation
is claimed. The new module ran zero inference. Next use: separately verify
a new fixed-camera geometry and make a genuine untouched-game check before
considering promotion.
