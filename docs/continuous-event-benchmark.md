# Reproduce a continuous event benchmark

Use separate checkouts for the frozen pipeline and the evaluator. Keep the video, weights, policy, geometry, reference and run directory outside version control. Store the pipeline commit, dependency versions, exact commands and SHA-256 hashes of all inputs beside the run. Give each replay an empty destination.

## Run the frozen pipeline

Start in the pipeline checkout. Use a local source whose timestamps match the camera anchors. The calibration reference must start at the first frame of the interval. Use an exclusive end time. Supply the matching policy and both local detector weights.

```powershell
python -m geometry.moving_camera $video $anchors $camera --start $start --end $end
python video_box_score.py $video $landmarks $policy $run --end $end --camera-timeline $camera --rim-ball-fallback --sparse-rim-review --render
python -m evaluation.verify_video_run $run --video $video --require-autonomous
```

Check that the native and rendered frame counts match the expected interval. Record camera and pipeline times separately. Measure peak dedicated GPU memory by process. The CPU path writes a constant zero to `cuda_allocated_mib`.

## Prepare a private reference

Review the original input without the predictions. Record the event type, unique ID and inclusive native frame bounds for each visible play. Record the actor and recipient only when supported. Use the pipeline's team and player ID conventions. Document estimated boundaries, occlusions and unresolved plays before scoring.

Use `first_frame_id`, `last_frame_id`, `source`, `event_types`, `events` and explicit `coverage_intervals` in the reference JSON. Each type maps to ordered, disjoint pairs of inclusive native frame IDs. Exclude unresolved intervals for the affected type. Keep uncertain labels in a separate file. The evaluator treats rows in `events` as positives. See `tests/test_event_replay.py` for synthetic examples.

## Score both modes

In the evaluation checkout, use a new file for each report.

```powershell
python -m evaluation.event_replay "$run/events/events.json" $reference $report
python -m unittest discover -s tests -p test_event_replay.py
```

The evaluator pairs events within each type by ordered one-to-one interval overlap. It maximizes the match count and then minimizes endpoint error. Inspect `per_type` for matched IDs, false positive IDs, false negative IDs and predictions that cross coverage boundaries. Selected positives outside coverage stay separate.

The `micro` totals pool counts across the declared types within their covered intervals. Check both the event types and coverage before comparing runs. The `confirmed` mode counts only confirmed events. The `including_review` mode also counts proposals. A proposal match says nothing about whether the outcome, points or player were correct. See the field-level results for those checks.

Player accuracy divides correct actor IDs by reported actor IDs on matched events with a known reference actor. Coverage divides those reports by all known reference actors, including missed events. A zero denominator yields JSON null. For a missed event, inspect the native ball observations, registered rim, possession rows and event prerequisites before assigning a cause.
