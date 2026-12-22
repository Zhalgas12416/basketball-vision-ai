"""Verify native evidence and box-score attribution in a completed video run."""

import argparse
from collections import Counter
import json
from pathlib import Path

import av
import pyarrow.parquet as pq

from basketball_run import box_scores


def check(run, perception_cache=None):
    def load(path):
        return json.loads((run/path).read_text(encoding="utf-8"))

    perception = perception_cache or run/"perception"
    timing = pq.read_table(perception/"frames.parquet").to_pylist()
    if not timing:
        raise ValueError("Empty native timeline")
    native = {r["frame_id"]: r["timestamp_s"] for r in timing}
    summary = load("summary.json")
    for name in ("timeline", "ball_trajectory"):
        rows = pq.read_table(run/f"analytics/{name}.parquet", columns=["frame_id", "timestamp_s"]).to_pylist()
        if [(r["frame_id"], r["timestamp_s"]) for r in rows] != list(native.items()):
            raise ValueError(f"{name} differs from the native frame timeline")
    if len(native) != len(timing) or len(native) != summary["frames"]:
        raise ValueError("Native frame count mismatch")
    events = load("events/events.json")
    ids = {e["event_id"] for e in events}
    for event in events:
        points = [(event["start_frame_id"], event["timestamp_s"]),
                  (event["end_frame_id"], event["end_timestamp_s"])]
        points.extend((r["frame_id"], r["timestamp_s"]) for r in event["evidence"])
        if any(native.get(frame) != time for frame, time in points):
            raise ValueError(f"Event {event['event_id']} has misaligned native evidence")
        if any(event[k] not in ids for k in ("shot_event_id", "pass_event_id") if k in event):
            raise ValueError(f"Event {event['event_id']} refers to a missing event")
    if box_scores(events) != load("events/box_score.json"):
        raise ValueError("Box score differs from the event ledger")
    video = run/"events/annotated_tracking.mp4"
    rendered_frames = None
    if video.exists():
        with av.open(str(video)) as stream:
            rendered_frames = sum(1 for _ in stream.decode(video=0))
        if rendered_frames != len(native):
            raise ValueError("Annotated video frame count differs from the source interval")
    return dict(native_frames=len(native), rendered_frames=rendered_frames,
                duration_s=timing[-1]["timestamp_s"] - timing[0]["timestamp_s"],
                event_status=dict(Counter(e["status"] for e in events)), box_score_matches_events=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--perception-cache", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.run, args.perception_cache), indent=2))
