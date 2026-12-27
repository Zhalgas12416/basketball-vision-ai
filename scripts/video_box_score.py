"""Run fixed-camera basketball analytics from a local video and court geometry."""

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from adapters.video import iter_frames, read_reference
from scripts.basketball_run import run as export_events
from configs import config, trajectory as cfg
from scripts.experimental_pipeline import run as perceive
from geometry.calibration import fit_calibration
from geometry.moving_camera import load_camera_timeline
from geometry.trajectory import reconstruct
from scripts.timeline_run import arrays, assemble, join_experimental, peak_memory, write_csv


def rim_ball_fallback(sequence, camera, video):
    """Fill native ball gaps around currently registered rims, preserving the cache."""
    from adapters.basketball_yolox import load_specialist

    counts = {"calls": 0, "boxes": 0}
    targets = {ball.frame_id: row["rim"] for (_, ball), row in zip(sequence, camera, strict=True)
               if ball.bbox_xyxy is None and row["rim"] is not None}
    if not targets:
        return counts
    side = 640
    detect = load_specialist((0, 0, side, side), config.BALL_MIN_CONFIDENCE, counts=counts)
    first = sequence[0][1]
    last = sequence[-1][1]
    pending = set(targets)
    for frame in iter_frames(video, first.timestamp_s, last.timestamp_s + 1e-7):
        rim = targets.get(frame.frame_id)
        if rim is None:
            continue
        pending.remove(frame.frame_id)
        index = frame.frame_id - first.frame_id
        people, ball = sequence[index]
        if ball.frame_id != frame.frame_id or abs(ball.timestamp_s - frame.timestamp_s) > 1e-6:
            raise ValueError("Rim crop differs from the native ball frame")
        w, h = frame.image.size
        if min(w, h) < side:
            raise ValueError("Rim ball fallback requires a raster at least 640 by 640 pixels")
        x = max(0, min(w-side, round((rim[0]+rim[2])/2-side/2)))
        y = max(0, min(h-side, round((rim[1]+rim[3])/2-side/2)))
        hits = detect(ball.clip_id, replace(frame, ball_roi=(x, y, x+side, y+side)))
        if hits:
            sequence[index] = people, hits[0]
    if pending:
        raise ValueError("Source video did not cover all requested rim crops")
    return counts


def export_timeline(perception, model, destination, *, role_video=None, camera=None, rim_ball_video=None):
    """Apply the fixed production-independent trajectory defaults without labels."""
    sequence, players, teams = join_experimental(perception, perception, model, role_video=role_video, camera=camera)
    rim_stats = rim_ball_fallback(sequence, camera, rim_ball_video) if rim_ball_video is not None else None
    times, coordinates = arrays(sequence)
    result = reconstruct(times, coordinates, "gap_ca", **cfg.DEFAULTS)
    timeline, balls, flat = assemble(sequence, players, teams, coordinates, result)
    destination.mkdir()
    for name, rows in (("timeline", timeline), ("players", players), ("ball_trajectory", balls)):
        pq.write_table(pa.Table.from_pylist(rows), destination/(name+".parquet"))
    write_csv(destination/"unified_timeline.csv", flat)
    named = [p for p in players if p["persistent_id"] is not None]
    claims = Counter((p["frame_id"], p["persistent_id"].split("-")[0]) for p in named)
    identity = dict(projected_player_rows=len(players), persistent_player_rows=len(named),
                    temporary_player_rows=len(players) - len(named),
                    same_frame_duplicate_claims=sum(n - 1 for n in claims.values()))
    metrics = dict(frames=len(timeline), identity=identity,
                   duration_s=float(times[-1] - times[0]),
                   possession_role_veto_rows=sum(bool(p.get("possession_role_veto")) for p in players),
                   reconstructed_ball_frames=int(np.isfinite(result["xy"][:, 0]).sum()), raw_ball_frames=int(np.isfinite(coordinates[:, 0]).sum()),
                   accepted_ball_frames=int(result["accepted"].sum()),
                   calibration=model, trajectory_options=cfg.DEFAULTS)
    if rim_stats is not None:
        metrics["rim_ball_specialist"] = rim_stats
        metrics["ball_sources"] = dict(Counter(ball.source for _, ball in sequence))
    (destination/"trajectory_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def load_perception_cache(cache, video, policy, model, end):
    saved = json.loads((cache/"summary.json").read_text(encoding="utf-8"))
    for source, field in ((video, "video_sha256"), (policy, "policy_sha256")):
        with source.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != saved[field]:
                raise ValueError(f"Perception cache does not match {field}")
    if (saved["start"] != model["reference"]["timestamp_s"] or saved["end"] != end
            or json.loads((cache/"calibration.json").read_text(encoding="utf-8")) != model):
        raise ValueError("Perception cache differs from the requested native interval or court calibration")
    if sum(saved.get("ball_sources", {}).values()) != saved["frames"]:
        raise ValueError("Perception cache requires one recorded ball decision per frame")
    return saved


def run(video, landmarks, policy, out, end, hoop, *, ball_roi=None, ball_diameter=32., render=False,
        reviewed_events=None, perception_cache=None, dark_lower_leg_veto=False, sparse_rim_review=False,
        camera_timeline=None, rim_ball=False, rim_foreground=False, scoreboard_profile=None, rim_backfill=False,
        shot_attribution_blue_team=None, shot_launch_recovery=False, shot_attribution_dark_zero_team=None,
        outside_rim_review=False, rebound_attribution_blue_team=None, rim_lateral_recovery=False):
    start = perf_counter()
    model = fit_calibration(json.loads(landmarks.read_text(encoding="utf-8-sig")))
    ref = model["reference"]
    if end is not None and (not isfinite(end) or end - ref["timestamp_s"] <= .8):
        raise ValueError("Select a native interval longer than the 0.8-second team calibration")
    if rim_ball and camera_timeline is None:
        raise ValueError("Rim ball fallback requires a moving-camera timeline")
    if rim_foreground and (camera_timeline is None or not sparse_rim_review):
        raise ValueError("Rim foreground recovery requires moving-camera sparse review")
    if rim_backfill and not rim_foreground:
        raise ValueError("Rim backfill requires foreground recovery")
    if rim_lateral_recovery and not rim_foreground:
        raise ValueError("Lateral rim recovery requires rim foreground recovery")
    if outside_rim_review and not rim_foreground:
        raise ValueError("Outside-rim review requires rim foreground recovery")
    if rebound_attribution_blue_team is not None and not outside_rim_review:
        raise ValueError("Rebound jersey attribution requires outside-rim review")
    if camera_timeline is not None and (hoop is not None or ball_roi is not None):
        raise ValueError("Moving-camera runs require full-frame ball search and per-frame rims")
    width, height = ref["image_size"]
    for name, box in (("Rim", hoop), ("Ball search", ball_roi)):
        if box is not None and not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
            raise ValueError(f"{name} box must be inside the native image")
    frame = read_reference(video, ref["timestamp_s"])
    if (frame.frame_id != ref["frame_id"] or frame.image.size != (width, height)
            or abs(frame.timestamp_s - ref["timestamp_s"]) > 1e-6):
        raise ValueError("Video does not match the supplied court reference frame")
    if perception_cache is not None:
        if ball_roi is not None or ball_diameter != 32.:
            raise ValueError("Ball detection options cannot modify a saved perception cache")
        if out.resolve().is_relative_to(perception_cache.resolve()):
            raise ValueError("Replay output must be outside the perception cache")
        capture = load_perception_cache(perception_cache, video, policy, model, end)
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
    perception_start = perf_counter()
    if perception_cache is None:
        capture = perceive(video, policy, perception, ref["timestamp_s"], end, .8,
                           jerseys=True, bridge_gaps=True, jersey_read_spacing=.06, guarded_readers=True,
                           light_read_spacing=.03, jersey_reentry=True, clip_id=ref["clip_id"],
                           capture_ball=True, ball_fallback=fallback)
        (perception/"calibration.json").write_text(json.dumps(model, indent=2), encoding="utf-8")
    else:
        perception = perception_cache
    analytics_start = perf_counter()
    camera = load_camera_timeline(camera_timeline, capture, ref) if camera_timeline is not None else None
    projection = export_timeline(perception, model, analytics, role_video=video if dark_lower_leg_veto else None,
                                 camera=camera[0] if camera is not None else None, rim_ball_video=video if rim_ball else None)
    if projection["frames"] != capture["frames"]:
        raise ValueError("Perception frame count differs from the exported native timeline")
    if camera_timeline is not None:
        copyfile(camera_timeline, analytics/"camera_geometry.parquet")
    event_start = perf_counter()
    result = export_events(analytics, events, hoop, video=video if render else None,
                           reviewed_events=reviewed_events, sparse_rim_review=sparse_rim_review, camera=camera,
                           rim_foreground_video=video if rim_foreground else None,
                           scoreboard=(video, scoreboard_profile) if scoreboard_profile is not None else None,
                           rim_backfill=rim_backfill, shot_attribution_blue_team=shot_attribution_blue_team,
                           shot_attribution_dark_zero_team=shot_attribution_dark_zero_team,
                           shot_launch_recovery=shot_launch_recovery,
                           outside_rim_perception=perception if outside_rim_review else None,
                           rebound_attribution_blue_team=rebound_attribution_blue_team,
                           rim_lateral_recovery=rim_lateral_recovery)
    finished = perf_counter()
    timings = dict(perception=analytics_start-perception_start if perception_cache is None else None,
                   analytics=event_start-analytics_start, events_and_optional_render=finished-event_start)
    summary = dict(video_sha256=capture["video_sha256"], policy_sha256=capture["policy_sha256"],
                   frames=projection["frames"], duration_s=projection["duration_s"],
                   identity=projection["identity"], timings_s=timings,
                   peak_rss_mib=peak_memory(), device="CPU", cuda_allocated_mib=0,
                   reconstructed_ball_frames=projection["reconstructed_ball_frames"], ball_sources=capture["ball_sources"],
                   raw_ball_frames=projection["raw_ball_frames"],
                   accepted_ball_frames=projection["accepted_ball_frames"],
                   specialist=counts if perception_cache is None else None,
                   perception_reused=perception_cache is not None,
                   dark_lower_leg_veto=dark_lower_leg_veto,
                   possession_role_veto_rows=projection["possession_role_veto_rows"], events=result, elapsed_s=finished-start)
    if rim_ball:
        summary["rim_ball_specialist"] = projection["rim_ball_specialist"]
        summary["ball_sources"] = projection["ball_sources"]
    if camera is not None:
        summary["moving_camera"] = dict(registered_frames=sum(r["anchor_id"] is not None for r in camera[0]),
                                        visible_rim_frames=sum(r["rim"] is not None for r in camera[0]))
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
    parser.add_argument("--perception-cache", type=Path, help="reuse the perception directory from a completed run")
    parser.add_argument("--dark-lower-leg-veto", action="store_true",
                        help="opt in to the local dark-trouser possession profile")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--sparse-rim-review", action="store_true",
                        help="queue observed rim crossings separated by a brief evidence gap")
    parser.add_argument("--camera-timeline", type=Path, help="native geometry exported by geometry.moving_camera")
    parser.add_argument("--rim-ball-fallback", action="store_true", help="fill ball gaps with the moving rim crop")
    parser.add_argument("--rim-foreground-recovery", action="store_true",
                        help="recover native foreground evidence inside observed gaps near the moving rim")
    parser.add_argument("--rim-backfill", action="store_true",
                        help="look backward from an observed descent below the rim")
    parser.add_argument("--rim-lateral-recovery", action="store_true",
                        help="search native frames bracketed by an approach and an outside-rim descent")
    parser.add_argument("--scoreboard-profile", type=Path,
                        help="corroborate shot candidates with a configured on-screen scoreboard")
    parser.add_argument("--shot-attribution-blue-team", choices=("A", "B"),
                        help="use release and jersey evidence when this team wears light jerseys with blue digits")
    parser.add_argument("--shot-attribution-dark-zero-team", choices=("A", "B"),
                        help="look for an isolated bright jersey 0 on this dark-kit team")
    parser.add_argument("--shot-launch-recovery", action="store_true",
                        help="search native frames just before the first observed shot flight")
    parser.add_argument("--outside-rim-review", action="store_true",
                        help="propose misses and rebounds from observed outside-rim descents")
    parser.add_argument("--rebound-attribution-blue-team", choices=("A", "B"),
                        help="read jerseys on continuous rebound tracks for the light kit with blue digits")
    args = parser.parse_args()
    print(json.dumps(run(args.video, args.landmarks, args.policy, args.out, args.end, args.hoop,
                         ball_roi=args.ball_roi, ball_diameter=args.ball_diameter, render=args.render,
                         reviewed_events=args.reviewed_events, perception_cache=args.perception_cache,
                         dark_lower_leg_veto=args.dark_lower_leg_veto,
                         sparse_rim_review=args.sparse_rim_review, camera_timeline=args.camera_timeline,
                         rim_ball=args.rim_ball_fallback, rim_foreground=args.rim_foreground_recovery,
                         scoreboard_profile=args.scoreboard_profile, rim_backfill=args.rim_backfill,
                         shot_attribution_blue_team=args.shot_attribution_blue_team,
                         shot_attribution_dark_zero_team=args.shot_attribution_dark_zero_team,
                         shot_launch_recovery=args.shot_launch_recovery,
                         outside_rim_review=args.outside_rim_review,
                         rebound_attribution_blue_team=args.rebound_attribution_blue_team,
                         rim_lateral_recovery=args.rim_lateral_recovery), indent=2))
