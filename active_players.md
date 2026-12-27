# Screening tracked people before jersey inference

Add `--active-filter audit` to an existing identify command to record evidence
without changing sampling. Use `--active-filter filter` to skip unlikely player
crops before either reader. The default is off. No mode deletes player boxes.
For a camera where short players are important, evaluate untrimmed detections.
The earlier --player-height detector option removes boxes before this step.

The output active_players.jsonl contains one record per preview observation.
Join it on frame_id and temp_track_id within a clip. The retain flag applies to
that observation only. A skipped crop can still receive a stitched identity
from another frame. The skipped count differs from net model calls saved
because the interval sampler can select a later crop instead.

## Evidence and decisions

- Connected areas of dominant floor colour approximate the visible playing
  surface. The signed distance of the foot midpoint to its contour is scaled
  by box height. Paint can extend outside the sidelines.
- The scale prior favours heights around 20% of the image. A robust line fits
  apparent height against image foot row. Its slope is the median of pairwise
  slopes over sufficiently separated rows. This approximation can fail for
  overhead cameras, mixed elevations or large zoom changes.
- The logistic model uses centred features 2x-1 and zero for missing features.
  Coefficients were fitted to 27 players and 52 nonplayers on four frames.
  Probability is an experimental estimate. Avoid interpreting it as a reliable
  confidence percentage. The motion and geometry rules are separate safeguards.
- Relative movement can rescue a player. Camera shift is subtracted only with
  sufficient consensus. Standing still cannot independently trigger rejection.
- Shirt and shorts colour consistency is logged for analysis. Adding it to
  the regression did not improve the rejection count on the comparison stills.
- Use --static-court only with a verified fixed-camera image-to-metres transform
  covering the whole court. Lane-only calibrations are invalid. A camera pan
  invalidates a fixed transform. Neither available recording could validate
  this optional mode in metres.

## Reproduction

Use the PNG, times.json, proposal JSON and CSV layout in player_tracking.md.
Use a separate folder per sequence and assign player, other or ignore in the
role column. Run `python -m scripts.active_benchmark runs/sample runs/sample/roles.csv`.
The benchmark uses tiled proposals, rejoining, appearance matching and the
same JPEG preview scale as identify. It measures retention conditional on
a box match. It cannot count detector misses as recovered people.
The height-only comparison screens the same matched boxes after tracking.
Use --fit only on development data to print fitted coefficients.

Available labels cover selected people on two recordings. They include
correlated observations and informed exploratory rule selection. Test on a
new game before enabling by default. Compare both jersey errors and actual
model inputs under the intended routing policy.
