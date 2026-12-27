"""Compare bounded rim searches using detections from a verified dense autonomous run."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.basketball_run import run as export_events
from configs import trajectory as config
from evaluation.event_replay import evaluate
from evaluation.verify_video_run import check_autonomous_export
from geometry.moving_camera import load_camera_timeline
from geometry.trajectory import reconstruct
from scripts.timeline_run import arrays, assemble, join_experimental


def schedule(eligible, hits, stride, phase, radius):
    """Expand once around directly observed probe hits, within eligible native frames."""
    if stride < 2 or radius < 0 or not 0 <= phase < stride:
        raise ValueError("Expected a stride of at least two, a valid phase and a nonnegative radius")
    probes = {frame for frame in eligible if frame % stride == phase}
    seeds = probes & hits
    expanded = {frame for seed in seeds for frame in range(seed-radius, seed+radius+1)}
    return probes | (expanded & eligible)


def uniform(eligible, budget, phase, phases):
    """Select exactly the paired policy's call budget in chronological order."""
    ordered = sorted(eligible)
    return {ordered[(index*phases+phase)*len(ordered)//(budget*phases)] for index in range(budget)}


def replay(stream, players, teams, raw_hits, requested, destination, camera):
    sequence = []
    for people, ball in stream:
        hit = raw_hits.get(ball.frame_id) if ball.frame_id in requested else None
        if hit is not None:
            u, v = hit["raw_u"], hit["raw_v"]
            ball = replace(ball, source="fallback", confidence=hit["ball_confidence"],
                           bbox_xyxy=(u-1, v-1, u+1, v+1))
        sequence.append((people, ball))
    times, coordinates = arrays(sequence)
    trajectory = reconstruct(times, coordinates, "gap_ca", **config.DEFAULTS)
    timeline, balls, _ = assemble(sequence, players, teams, coordinates, trajectory)
    destination.mkdir()
    for name, rows in (("timeline", timeline), ("players", players), ("ball_trajectory", balls)):
        pq.write_table(pa.Table.from_pylist(rows), destination/(name+".parquet"))
    export_events(destination, destination/"events", camera=camera, sparse_rim_review=True)
    ledger = json.loads((destination/"events/events.json").read_text(encoding="utf-8"))
    return ledger, balls


def compare(dense_run, reference, output, *, stride, radius, perception_cache=None):
    def data(path):
        return json.loads(path.read_text(encoding="utf-8"))

    cache = perception_cache or dense_run/"perception"
    analytics = dense_run/"analytics"
    event_export = dense_run/"events"
    original = data(event_export/"events.json")
    check_autonomous_export(event_export, data(event_export/"summary.json"), original)
    dense_summary = data(dense_run/"summary.json")
    capture = data(cache/"summary.json")
    if dense_summary["video_sha256"] != capture["video_sha256"]:
        raise ValueError("Dense results and perception belong to different recordings")
    if dense_summary["policy_sha256"] != capture["policy_sha256"]:
        raise ValueError("Dense results and perception use different role policies")
    model = data(cache/"calibration.json")
    camera = load_camera_timeline(analytics/"camera_geometry.parquet", capture, model["reference"])
    stream, players, teams = join_experimental(cache, cache, model, camera=camera[0])
    eligible = {ball.frame_id for (_, ball), row in zip(stream, camera[0], strict=True)
                if ball.bbox_xyxy is None and row["rim"] is not None}
    dense_balls = pq.read_table(analytics/"ball_trajectory.parquet").to_pylist()
    raw_hits = {row["frame_id"]: row for row in dense_balls
                if row["frame_id"] in eligible and row["ball_source"] == "fallback" and row["raw_u"] is not None}
    if dense_summary.get("rim_ball_specialist") != {"calls": len(eligible), "boxes": len(raw_hits)}:
        raise ValueError("Dense run must contain a specialist decision for each eligible rim frame")

    planned = [("dense", eligible)]
    for phase in range(stride):
        adaptive = schedule(eligible, raw_hits.keys(), stride, phase, radius)
        planned += [(f"probe-{phase}", adaptive),
                    (f"uniform-{phase}", uniform(eligible, len(adaptive), phase, stride))]
    output.mkdir()
    results = {}
    for name, requested in planned:
        ledger, balls = replay(stream, players, teams, raw_hits, requested, output/name, camera)
        if name == "dense":
            columns = ("frame_id", "timestamp_s", "accepted", "raw_u", "raw_v", "ball_source")
            if ledger != original or any(any(a[k] != b[k] for k in columns)
                                         for a, b in zip(balls, dense_balls, strict=True)):
                raise ValueError("Dense control failed to reproduce the input ledger and ball decisions")
        report = evaluate(ledger, reference)
        results[name] = dict(calls=len(requested), sampled_frame_ids=sorted(requested),
                             accepted_frame_ids=[b["frame_id"] for b in balls if b["accepted"]],
                             exact_ledger_match=ledger == original, metrics=report)
    return dict(video_sha256=capture["video_sha256"], stride=stride, radius=radius,
                inference_executed=False, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dense_run", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--perception-cache", type=Path)
    parser.add_argument("--stride", type=int, required=True)
    parser.add_argument("--radius", type=int, required=True)
    args = parser.parse_args()
    if args.stride < 2 or args.radius < 0:
        parser.error("stride must be at least two and radius must be nonnegative")
    reference = json.loads(args.reference.read_text(encoding="utf-8-sig"))
    report = compare(args.dense_run, reference, args.output, stride=args.stride, radius=args.radius,
                     perception_cache=args.perception_cache)
    with (args.output/"comparison.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
