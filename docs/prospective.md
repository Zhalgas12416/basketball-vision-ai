# C.2I prospective game validation

**Blocked on independent data.** The December 28 inventory found seven Studio
sessions, five with labels. All five belong to the four previously inspected
ball-v2 recordings. The eight games_01 sources, court_02 and E-BARD cohorts
already have development or review exposure. None qualified as a fresh, jointly
labeled cohort. No new inference or performance estimate. Keep both policies
experimental. The [locked protocol](../evaluation/c2_dot_dec27/validation_protocol.json)
from fbcc457 is mandatory.

## Local setup and manifest schema

Use Python 3.12 and the existing evaluation dependencies. Work from the new
checkout root. Copy [the empty manifest](../configs/prospective.empty.json)
into an ignored runs/c2i directory. All paths are relative to the manifest
unless absolute. Use UTF-8 JSON without a BOM. Keep footage, source identities,
annotations and caches outside Git. Compute lowercase hashes on the complete
files, e.g. `(Get-FileHash -Algorithm SHA256 .\game.mp4).Hash.ToLowerInvariant()`.

- Keep version 1. Fix an integer seed and frame counts before seeing any
  detections. Use at least three different games, preferably different
  venues/views and a campus game. Only native 1920 × 1080 recordings with
  monotonically increasing source PTS are supported. Do not resize footage.
- Set old_ball_manifest to ball-v2/manifest.json, old_role_manifest to
  detector-role/manifest.json and old_game_ids to games_01/ids.txt. The
  harness pins these inputs. Set assets.player and assets.native to the
  OpenCV Zoo YOLOX-S and basketball YOLOX-M ONNX files, assets.ebard to
  BODD_yolov8n_0001.onnx, assets.policy to team-role-detector-referee-guard.json,
  and assets.tables to the C.1 calibration_tables.json. All five are hash checked.
- history is a private JSON array of previously inspected recordings with
  game_id, recording_id, fixture, origin and sha256 strings. Include every
  encoding of every previously inspected recording and at least all four
  Studio hashes. The separate E-BARD and games_01 indexes supplement this list.
  Record canonical event IDs across edits, canonical recording IDs across
  re-encodes, stable source URLs or capture IDs, and local game date plus
  canonical team IDs as YYYY-MM-DD|team-a|team-b. Team order is normalized.
  Use the same naming scheme for history and candidates. Compare schedules,
  provenance, prior excerpts, alias IDs and known training corpora manually.
  Reject uncertain games. Only then set history_complete true, history_reviewed_by
  to the reviewer ID, and history_sha256 to the history file hash. The harness
  checks declared evidence and conflicts. It cannot prove that an undisclosed
  edit or a differently named event is independent.
- games is an array with one object per new game. Example shape below. Use
  evidence specific to each game. Empty fields must be completed before the
  corresponding stage. Freeze a sufficiently large initial draw. The example
  count does not guarantee enough confirmed absences.

```json
{
  "game_id": "league-season-event-id",
  "recording_id": "original-capture-id",
  "origin": "local:original-capture-id",
  "fixture": "2026-12-28|team-a|team-b",
  "full_game": true,
  "independence_verified": true,
  "independence_evidence": "private log reference for schedule and prior-source checks",
  "video": "game.mp4",
  "sha256": "",
  "player_frames": 50,
  "ball_frames": 250,
  "labels": "game.labels.json",
  "labels_sha256": ""
}
```

## Freeze samples and annotate blind

```powershell
python main.py evaluate --diagnostic prospective --stage sample --config runs/c2i/manifest.json
```

The sample stage reads every frame without detectors. It writes selection.json
once. Copy the printed hash into selection_sha256. The draw uses Python random
sampling without replacement seeded by the seed and full-game digest. The
first 40–50 draws receive role labels. All draws receive ball labels. The
saved list is sorted by frame. Every later command reconstructs the draw and
checks the source file, timestamps and selected rows. Keep contiguous tracking
clips separate. Never redraw after inspecting predictions.

Use [Studio](annotation-studio.md) state conventions. Studio random clips are
not automatically the same sample. Join only by the full recording hash and
exact source_pts in the same time base. Annotate missing selected frames
manually from the original recording. Do not infer global frame numbers from
clip_frame or fps. Save one JSON object per game's labels file, as follows.

```json
{
  "game_id": "league-season-event-id",
  "sha256": "full recording SHA256",
  "selection_sha256": "selection file SHA256",
  "time_base": [1, 90000],
  "width": 1920,
  "height": 1080,
  "mode": "blind",
  "blind": true,
  "annotator": "reviewer-id",
  "method": "manual",
  "model_assisted": false,
  "labels": [
    {
      "frame": 123,
      "source_pts": 369000,
      "state": "partial",
      "u": 1042,
      "v": 398,
      "exhaustive": true,
      "truth": [
        {"role": "player", "box": [800,250,900,495], "inbound": false, "boundary": false},
        {"role": "referee", "box": [120,200,220,415]}
      ]
    },
    {"frame": 190, "source_pts": 570000, "state": "occluded"}
  ]
}
```

Use exactly the selected frame and source_pts pairs in order. Use native
upper-left pixel coordinates. Enter visible or partial with a center only
when the center can be marked. For absent (confirmed outside the view),
occluded (hidden), or unresolved, omit u and v or use null. Skips block the
run. On players=true rows label all active players including inbounders, all
officials and identifiable bench and spectators. Use ambiguous where uncertain.
Use clipped [left, top, right, bottom] boxes. Mark inbound for a player
putting the ball back in play and boundary for feet touching or beyond a
boundary. Mark uncertainty as ambiguous rather than guessing. Set exhaustive
only after review. Omit truth on other rows. Set labels_sha256 after saving.
Blind annotators must never see model outputs. No predictions or pseudo-labels.

## Run and interpret

```powershell
python main.py evaluate --diagnostic prospective --stage preflight --config runs/c2i/manifest.json
python main.py evaluate --diagnostic prospective --stage collect --config runs/c2i/manifest.json
python main.py evaluate --diagnostic prospective --stage score --config runs/c2i/manifest.json
```

Preflight requires 1,000 pooled player observations, 200 visible/partial balls,
100 confirmed absences and positive player and ball labels in every game.
Thirty partials are a target. Stop if short and register additional independent
games before inference. Collection always repeats preflight. It uses sequential
OpenCV CPU networks, one frame at a time. It reports wall time including
decoding and checks. VRAM is unmeasured. The exclusive cache directory contains
outputs.json, complete.json and, after scoring, result.json. Only score can
reuse the cache. It checks hashes, revision, software and row identity.
Repeated scoring requires identical metrics. Never reuse fixed-grid threshold
replays or collect alternative settings on these games.

Player selection keeps combined >=0.60 and appends calibrated >=0.15 candidates
in descending original confidence with IoU <0.50 to every kept box. Only after
forming that union apply role >=0.24172594571122372 to additions. Score players
and officials jointly one-to-one at IoU >=0.50. Precision counts all proposals.
Ambiguous labels are excluded from positive references. Remaining predictions
overlapping them are reported and conservatively remain false positives.
Crowded means IoU >=0.30 with another player or official, small means height
<64 pixels at detector scale. Compare matched reference sets after reassignment.

Ball selection uses six native .42 tiles and only on abstention the nine
E-BARD regions at .5149248838424683. Stable top one is unchanged by lower-ranked
deduplication. Wrong locations contribute FP and FN. Only confirmed absence
enters absence FPR. Occluded and unresolved output counts are separate.
Report all games, paired pooled rates and 2,000 paired game-bootstrap draws.
Three games give limited uncertainty estimates. Player gates require 85% recall,
67.44% precision and zero lost incumbent references. Ball gates require +5 pp
at 16 pixels, >=80% precision and <=5 pp additional absence FPR. Inspect all
games and subgroups before any decision. Neither gate changes production.
