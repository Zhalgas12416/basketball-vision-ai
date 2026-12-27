"""Run the opt-in team, role, and identity pipeline on one native video interval."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from adapters.active_player import cues, decide
from adapters.association import associate_players
from adapters.ball_detector import merge_ball
from adapters.player_cues import MotionSupport
from adapters.track_cache import write_tracks
from adapters.video import iter_frames
from adapters.yolox import detect_frames
from configs import config
from identification.foreground_features import extract as foreground, VARIANTS
from identification.jersey_reentry import reacquire_jerseys
from identification.light_jersey import read_light
from identification.recovery_identity import bridge_short_gaps, resolve
from identification.recovery_jersey import build_reader
from identification.role_classifier import role_features
from identification.role_texture import texture_features
from identification.team_policy import apply_prepared_policy
from identification.uniform_features import extract, swatch
from scripts.team_run import dump


TEAMS = ("A", "B")
DEFAULT_JERSEY_READ_SPACING = .12


def evidence(stream, settings, calibration):
    rows, role, texture, tracks, timing = [], [], [], [], []
    motion = MotionSupport()
    feature = settings["policy"]["feature"]
    start = None
    for frame, observations in stream:
        if start is None:
            start = frame.timestamp_s
        people = [r for r in observations if r.label == "player"]
        signals = cues(frame.image, frame.image.size, people, frame.timestamp_s, motion)
        rgb = np.asarray(frame.image)
        timing.append(dict(frame_id=frame.frame_id, timestamp_s=frame.timestamp_s,
                           width=frame.image.width, height=frame.image.height))
        tracks.extend(observations)
        for obs, signal in zip(people, signals, strict=True):
            box = obs.bbox_xyxy
            probability, active, reason = decide(signal)
            vector = (foreground(rgb, box, variant=feature) if feature in VARIANTS
                      else extract(rgb, box, region=feature))
            rows.append(dict(
                clip_id=obs.clip_id, frame_id=obs.frame_id, timestamp_s=obs.timestamp_s,
                temp_track_id=obs.temp_track_id, box=box, confidence_detector=obs.confidence,
                x1=box[0], y1=box[1], x2=box[2], y2=box[3],
                original_source=obs.source, active=active, active_score=probability, active_reason=reason,
                calibration=frame.timestamp_s-start < calibration, rgb=swatch(rgb, box),
                vectors={(feature, "hsv"): vector},
            ))
            role.append(role_features(rgb, box, signal))
            if "detector_referee_guard" in settings:
                texture.append(texture_features(rgb, box))
    if not rows:
        raise ValueError("No player proposals in the selected video interval")
    return rows, np.asarray(role), np.asarray(texture), tracks, timing


def jersey_stage(rows, frames, *, bridge_gaps=False, read_spacing=DEFAULT_JERSEY_READ_SPACING,
                 guarded_readers=False, light_read_spacing=None):
    reader = build_reader()
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["frame_id"]].append(row)
        team = row["team"] if row["team"] in TEAMS and not row["calibration"] else None
        row.update(prior_team=team, prior_id=row["temp_track_id"], provenance="DETECTED",
                   number_read=None, read_score=0.)
        if guarded_readers:
            row["reader_method"] = None
    last_read, last_light = {}, {}
    calls, light_calls = 0, 0
    for frame in frames:
        rgb = np.asarray(frame.image)
        for row in grouped[frame.frame_id]:
            key = row["temp_track_id"]
            if row["prior_team"] is None:
                continue
            now = frame.timestamp_s
            dark_due = now - last_read.get(key, -1.) >= read_spacing
            light_due = guarded_readers and (
                dark_due if light_read_spacing is None else now - last_light.get(key, -1.) >= light_read_spacing
            )
            if not (dark_due or light_due):
                continue
            x, y, r, b = map(round, row["box"])
            crop = cv2.cvtColor(rgb[max(0,y):b,max(0,x):r], cv2.COLOR_RGB2BGR)
            number = None
            method = "dark"
            if dark_due:
                result = reader(crop)
                calls += 1
                last_read[key] = now
                number, confidence = result["number"], result["confidence"]
            if light_due:
                last_light[key] = now
                if not number:
                    number, confidence, _ = read_light(crop)
                    light_calls += 1
                    method = "light"
            if number:
                row.update(number_read=number, read_score=confidence)
                if guarded_readers:
                    row["reader_method"] = method
                sample = cv2.resize(crop[:max(1,len(crop)//2)], (20,24), interpolation=cv2.INTER_AREA)
                row["signature"] = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY).tobytes()
    identity = [dict(row) for row in rows]
    bridges = []
    if bridge_gaps:
        audit, conflicts, bridges = bridge_short_gaps(identity, guarded_readers=guarded_readers)
    else:
        audit, conflicts = resolve(identity, guarded_readers=guarded_readers)
    for row, resolved in zip(rows, identity, strict=True):
        for field in ("live_id", "player_id", "identity_confidence", "vote"):
            row[field] = resolved[field]
        row.pop("signature", None)
    metrics = dict(reader_calls=calls, reads=sum(bool(r["number_read"]) for r in rows),
                   live_identified_rows=sum("#" in r["live_id"] for r in rows),
                   offline_identified_rows=sum("#" in r["player_id"] for r in rows),
                   track_segments=audit, conflicts=conflicts, bridges=bridges)
    if light_read_spacing is not None:
        metrics["light_reader_calls"] = light_calls
    return metrics


def preview(rows, timing, frames, output):
    by_frame = defaultdict(list)
    for row in rows:
        by_frame[row["frame_id"]].append(row)
    step = median(b["timestamp_s"]-a["timestamp_s"] for a,b in zip(timing,timing[1:])) if len(timing)>1 else 1/30
    width, height = timing[0]["width"], timing[0]["height"]
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 1/step, (width,height))
    if not writer.isOpened():
        raise ValueError("Cannot create preview video")
    colors = {"A": (60,210,235), "B": (235,145,65)}
    try:
        for frame, meta in zip(frames, timing, strict=True):
            if frame.frame_id != meta["frame_id"]:
                raise ValueError("Preview frames differ from pipeline input")
            image = cv2.cvtColor(np.asarray(frame.image), cv2.COLOR_RGB2BGR)
            for row in by_frame[frame.frame_id]:
                x,y,r,b = map(round,row["box"])
                name = row.get("live_id",row["temp_track_id"])
                team = row["team"]
                color = colors.get(team,(155,155,155))
                cv2.rectangle(image,(x,y),(r,b),color,2)
                cv2.putText(image,f"{team} {name}",(x,max(20,y-5)),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2)
            cv2.putText(image,f"{frame.timestamp_s:.3f}s  frame {frame.frame_id}",(20,35),
                        cv2.FONT_HERSHEY_SIMPLEX,.9,(255,255,255),2)
            writer.write(image)
    finally:
        writer.release()


def run(video, policy, out, start, end, calibration, jerseys=False, render=False, bridge_gaps=False,
        *, jersey_read_spacing=None, guarded_readers=False, jersey_reentry=False, light_read_spacing=None,
        clip_id=None, capture_ball=False, ball_fallback=None):
    if bridge_gaps and not jerseys:
        raise ValueError("Gap bridging requires jersey evidence")
    if jersey_reentry and not jerseys:
        raise ValueError("Jersey re-entry requires --jerseys")
    if guarded_readers and not jerseys:
        raise ValueError("Guarded jersey readers require --jerseys")
    if light_read_spacing is not None:
        if not guarded_readers:
            raise ValueError("Light jersey read spacing requires --guarded-jersey-readers")
        if not isfinite(light_read_spacing) or light_read_spacing <= 0:
            raise ValueError("Light jersey read spacing must be a positive, finite number of seconds")
    if jersey_read_spacing is not None:
        if not jerseys:
            raise ValueError("Custom jersey read spacing requires --jerseys")
        if not isfinite(jersey_read_spacing) or jersey_read_spacing <= 0:
            raise ValueError("Jersey read spacing must be a positive, finite number of seconds")
    else:
        jersey_read_spacing = DEFAULT_JERSEY_READ_SPACING
    if not 0 < calibration or (end is not None and calibration >= end-start):
        raise ValueError("Calibration must be shorter than the selected interval")
    cv2.setNumThreads(4)
    settings = json.loads(policy.read_text(encoding="utf-8-sig"))
    if not settings.get("role_model") or not settings.get("assignment_role_gate") or not settings.get("detector_referee_guard"):
        raise ValueError("Supply the frozen detector-trained referee policy")
    def source():
        return iter_frames(video, start, end)
    out.mkdir(parents=True, exist_ok=False)
    begin = perf_counter()
    clip = clip_id or video.stem
    threshold = config.BALL_MIN_CONFIDENCE if capture_ball and ball_fallback is None else 1.
    stream = associate_players(detect_frames(source(), clip, ball_threshold=threshold),
                               appearance=True, person_score=config.PERSON_MIN_SCORE,
                               kit_min_score=config.PERSON_MIN_SCORE)

    def with_ball():
        for frame, observations in stream:
            fallback = (lambda clip, _frame, _time: ball_fallback(clip, frame)) if ball_fallback else None
            yield frame, merge_ball(clip, frame.frame_id, frame.timestamp_s, observations, fallback,
                                    min_confidence=config.BALL_MIN_CONFIDENCE)

    rows, role, texture, tracks, timing = evidence(with_ball() if capture_ball else stream, settings, calibration)
    measured = perf_counter()
    if end is None and timing[-1]["timestamp_s"] - timing[0]["timestamp_s"] < calibration:
        raise ValueError("Video ends before the team calibration period")
    output = apply_prepared_policy(rows, settings["policy"], settings["role_model"], role,
                                   assignment_role_gate=settings["assignment_role_gate"],
                                   detector_referee_guard=settings["detector_referee_guard"], texture=texture)
    linked = perf_counter()
    identity = (jersey_stage(output, source(), bridge_gaps=bridge_gaps, read_spacing=jersey_read_spacing,
                             guarded_readers=guarded_readers, light_read_spacing=light_read_spacing)
                if jerseys else None)
    if jersey_reentry:
        identity["reentries"] = reacquire_jerseys(output, source(), read_spacing=jersey_read_spacing)
        identity["offline_identified_rows"] = sum("#" in row["player_id"] for row in output)
    identity_time = perf_counter()-linked if jerseys else None
    write_tracks(out/"tracks.parquet", tracks)
    pq.write_table(pa.Table.from_pylist(timing), out/"frames.parquet")
    clean = [{k:v for k,v in row.items() if k not in ("vectors","rgb")} for row in output]
    pq.write_table(pa.Table.from_pylist(clean), out/"team_timeline.parquet")
    with policy.open("rb") as file:
        policy_hash = file_digest(file, "sha256").hexdigest()
    with video.open("rb") as file:
        video_hash = file_digest(file, "sha256").hexdigest()
    metrics = dict(video_sha256=video_hash, policy_sha256=policy_hash, start=start,end=end,calibration_seconds=calibration,
                   frames=len(timing), tracked_person_observations=len(rows), tracks=len({r["temp_track_id"] for r in rows}),
                   calibration_observations=sum(r["calibration"] for r in rows),
                   team_post_calibration=Counter(r["team"] for r in output if not r["calibration"]),
                   guard_abstentions=sum(r["reason"]=="referee_guard_abstention" for r in output),
                   capture_and_feature_s=measured-begin, classify_s=linked-measured, identity_s=identity_time,
                   identity=identity)
    if jerseys and jersey_read_spacing != DEFAULT_JERSEY_READ_SPACING:
        metrics["jersey_read_spacing_seconds"] = jersey_read_spacing
    if capture_ball:
        metrics["ball_sources"] = Counter(r.source for r in tracks if r.label == "basketball")
    if guarded_readers:
        metrics["guarded_jersey_readers"] = True
    if light_read_spacing is not None:
        metrics["light_jersey_read_spacing_seconds"] = light_read_spacing
    dump(out/"summary.json",metrics)
    if render:
        preview(output,timing,source(),out/"preview.mp4")
    return metrics


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("video","policy","out"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--start",type=float,required=True)
    cli.add_argument("--end",type=float,required=True)
    cli.add_argument("--calibration-seconds",type=float,default=.8)
    cli.add_argument("--jerseys",action="store_true")
    cli.add_argument("--render",action="store_true")
    cli.add_argument("--bridge-jersey-gaps",action="store_true")
    cli.add_argument("--jersey-read-spacing", type=float, metavar="SECONDS",
                     help="minimum time between CPU jersey read attempts per track (default: 0.12)")
    cli.add_argument("--guarded-jersey-readers", action="store_true",
                     help="use light-jersey fallback and require an extra vote for single-digit dark reads")
    cli.add_argument("--light-jersey-read-spacing", type=float, metavar="SECONDS",
                     help="set a separate light-reader interval for guarded jersey reads")
    cli.add_argument("--jersey-reentry", action="store_true",
                     help="reconfirm an earlier two-digit identity on a new track for offline output")
    args=cli.parse_args()
    report = run(args.video, args.policy, args.out, args.start, args.end, args.calibration_seconds,
                 args.jerseys, args.render, args.bridge_jersey_gaps, jersey_read_spacing=args.jersey_read_spacing,
                 guarded_readers=args.guarded_jersey_readers, jersey_reentry=args.jersey_reentry,
                 light_read_spacing=args.light_jersey_read_spacing)
    print(json.dumps({k:v for k,v in report.items() if k!="identity"},indent=2))
