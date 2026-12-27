# Optional offline uniform identification

Use this pass after player recovery on clips with navy A and white/green B uniforms.
The original tracks remain the baseline. For other kits, use the existing team
classifier and jersey pipeline until a suitable profile has been validated.

```powershell
.\.venv\Scripts\python.exe -m scripts.kit_run --video "local.mov" --timeline runs/unified/timeline.parquet --tracks runs/recovery/player_tracks_improved.parquet --size 2880 1800 --out runs/kit_new
```

Supply --roles with the clip role CSV to exclude marked officials. Optional
--labels accepts a single clip's recovery_people CSV for scoring after inference.
Use a new output directory. The CPU pass holds all cropped boxes for one short
continuous clip in RAM. It uses native BGR pixels and checks presentation times.

- kit_tracks.parquet retains the input tracking columns and live_id. The offline
  player_id and team can change. kit_read and kit_score describe the current
  image. kit_vote marks distinct evidence. kit_share is a vote fraction, not
  a calibrated probability. kit_segment splits abrupt box changes.
- review.csv lists unresolved observations. Review includes nonplayers if the
  upstream track table contains bench or spectator detections.
- metrics.json reports coverage counts and timing. Optional reference scoring
  matches boxes by IoU before evaluating identities. Absent count keys mean zero.

This pass fills gaps. A pre-existing wrong jersey can survive. A kit colour
does not establish that a person is playing. Two distinct pair reads can still
share a visual error. Check held-out games before changing the default.
