"""Run fixed-camera basketball analytics from a local video and court geometry."""

import argparse
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from adapters.video import read_reference
from basketball_run import run as export_events
from configs import config, trajectory as cfg
from experimental_pipeline import run as perceive
from geometry.calibration import fit_calibration
from geometry.trajectory import reconstruct
from timeline_run import arrays, assemble, join_experimental, write_csv


def export_timeline(perception, model, destination):
    """Apply the fixed production-independent trajectory defaults without labels."""
    sequence, players, teams = join_experimental(perception, perception, model)
    times, coordinates = arrays(sequence)
    result = reconstruct(times, coordinates, "gap_ca", **cfg.DEFAULTS)
    timeline, balls, flat = assemble(sequence, players, teams, coordinates, result)
    destination.mkdir()
    for name, rows in (("timeline", timeline), ("players", players), ("ball_trajectory", balls)):
        pq.write_table(pa.Table.from_pylist(rows), destination/(name+".parquet"))
    write_csv(destination/"unified_timeline.csv", flat)
    metrics = dict(frames=len(timeline), raw_ball_frames=int(np.isfinite(coordinates[:, 0]).sum()),
                   accepted_ball_frames=int(result["accepted"].sum()),
                   calibration=model, trajectory_options=cfg.DEFAULTS)
    (destination/"trajectory_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def run(video, landmarks, policy, out, end, hoop, *, ball_roi=None, ball_diameter=32., render=False,
        reviewed_events=None):
    start = perf_counter()
    model = fit_calibration(json.loads(landmarks.read_text(encoding="utf-8-sig")))
    ref = model["reference"]
    if end is not None and (not isfinite(end) or end - ref["timestamp_s"] <= .8):
        raise ValueError("Select a native interval longer than the 0.8-second team calibration")
    width, height = ref["image_size"]
    for name, box in (("Rim", hoop), ("Ball search", ball_roi)):
        if box is not None and not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
            raise ValueError(f"{name} box must be inside the native image")
    frame = read_reference(video, ref["timestamp_s"])
    if (frame.frame_id != ref["frame_id"] or frame.image.size != (width, height)
            or abs(frame.timestamp_s - ref["timestamp_s"]) > 1e-6):
        raise ValueError("Video does not match the supplied court reference frame")
    fallback = None
    counts = {}
    if ball_roi is not None:
        from adapters.basketball_yolox import load_specialist
        from adapters.color_ball import load_color_ball
        counts = {"calls": 0, "boxes": 0}
        color = load_color_ball(ball_roi, ball_diameter, config.BALL_MIN_CONFIDENCE)
        fallback = load_specialist(ball_roi, config.BALL_MIN_CONFIDENCE, color_filter=color, counts=counts)

    out.mkdir(parents=True, exist_ok=False)
    perception, analytics, events = out/"perception", out/"analytics", out/"events"
    capture = perceive(video, policy, perception, ref["timestamp_s"], end, .8,
                       jerseys=True, bridge_gaps=True, jersey_read_spacing=.06, guarded_readers=True,
                       light_read_spacing=.03, jersey_reentry=True, clip_id=ref["clip_id"],
                       capture_ball=True, ball_fallback=fallback)
    (perception/"calibration.json").write_text(json.dumps(model, indent=2), encoding="utf-8")
    projection = export_timeline(perception, model, analytics)
    result = export_events(analytics, events, hoop, video=video if render else None,
                           reviewed_events=reviewed_events)
    summary = dict(video_sha256=capture["video_sha256"], policy_sha256=capture["policy_sha256"],
                   frames=projection["frames"], ball_sources=capture["ball_sources"],
                   raw_ball_frames=projection["raw_ball_frames"],
                   accepted_ball_frames=projection["accepted_ball_frames"],
                   specialist=counts, events=result, elapsed_s=perf_counter()-start)
    (out/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "landmarks", "policy", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--end", type=float, help="end time in source seconds (defaults to the end of the video)")
    parser.add_argument("--hoop", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--ball-roi", type=int, nargs=4, help="enable local color and specialist CPU fallback")
    parser.add_argument("--ball-diameter", type=float, default=32.)
    parser.add_argument("--reviewed-events", type=Path)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.video, args.landmarks, args.policy, args.out, args.end, args.hoop,
                         ball_roi=args.ball_roi, ball_diameter=args.ball_diameter, render=args.render,
                         reviewed_events=args.reviewed_events), indent=2))
