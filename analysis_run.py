"""Reconcile cached players and ball boxes, then analyse one fixed-camera trial."""

import base64
import csv
from collections import Counter, defaultdict
from io import BytesIO
from itertools import groupby, zip_longest
import json
from pathlib import Path

from PIL import Image

from adapters.track_cache import read_tracks
from configs import config
from events.possession import possessions
from identification.teams import cluster_teams, sample_teams
from pipeline import save_json
from visualization.review import read_review, save_review


def frame_groups(run, ref):
    saved = json.loads((run / "calibration.json").read_text(encoding="utf-8"))["reference"]
    if any(saved[k] != ref[k] for k in ("clip_id", "image_size", "frame_id", "timestamp_s")):
        raise ValueError("Cache references differ")
    previous = None
    for index, rows in groupby(read_tracks(run / "tracks.parquet"), lambda r: r.frame_id):
        group = list(rows)
        time = group[0].timestamp_s
        if previous is None:
            if index != ref["frame_id"] or abs(time - ref["timestamp_s"]) > 1e-6:
                raise ValueError("Cache starts at the wrong frame or time")
        elif index <= previous[0] or time <= previous[1]:
            raise ValueError("Expected increasing frame IDs and timestamps")
        previous = index, time
        if any(r.clip_id != ref["clip_id"] or abs(r.timestamp_s - time) > 1e-6 for r in group):
            raise ValueError("Inconsistent clip or timestamp within frame")
        width, height = ref["image_size"]
        if any(r.bbox_xyxy and (r.bbox_xyxy[2] > width or r.bbox_xyxy[3] > height)
               for r in group):
            raise ValueError(f"Box outside the raster in frame {index}")
        people = [r for r in group if r.label in ("player", "referee")]
        ids = [r.temp_track_id for r in people if r.temp_track_id is not None]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate person ID in frame {index}")
        balls = [r for r in group if r.label == "basketball"]
        if len(balls) != 1:
            raise ValueError(f"Expected one ball or explicit gap in frame {index}")
        yield people, balls[0]
    if previous is None:
        raise ValueError("Empty track cache")


def aligned_frames(run, ball_run, ref):
    primary = frame_groups(run, ref)
    if ball_run is None:
        yield from primary
        return
    for a, b in zip_longest(primary, frame_groups(ball_run, ref)):
        if (a is None or b is None or a[1].frame_id != b[1].frame_id
                or abs(a[1].timestamp_s - b[1].timestamp_s) > 1e-6):
            raise ValueError("Player and ball caches must cover identical frames and timestamps")
        yield a[0], b[1]


def analyze(run, ball_run, excluded, out):
    ref = json.loads((run / "calibration.json").read_text(encoding="utf-8"))["reference"]
    review = read_review(run / "review.html")
    if review["clip_id"] != ref["clip_id"] or review["image_size"] != ref["image_size"]:
        raise ValueError("Preview and cache references differ")
    previews = {f["id"]: f for f in review["frames"]}
    samples = defaultdict(list)
    seen = set()
    ball_count = 0
    for people, ball in aligned_frames(run, ball_run, ref):
        for person in people:
            key = person.temp_track_id
            if person.label == "player" and key is not None:
                samples.setdefault(key, [])
        ball_count += int(ball.bbox_xyxy is not None)
        frame = previews.get(ball.frame_id)
        if frame is None:
            continue
        if abs(frame["t"] - ball.timestamp_s) > 1e-6:
            raise ValueError("Preview and track timestamps differ")
        players = [p for p in people if p.label == "player"]
        if [(p.temp_track_id, p.bbox_xyxy) for p in players] != [
                (p["id"], tuple(p["box"])) for p in frame["players"]]:
            raise ValueError("Preview and player boxes differ")
        seen.add(ball.frame_id)
        frame["ball"] = None
        frame["ball_source"] = ball.source
        if ball_run is not None:
            # The base preview's search window belongs to its original ball stream.
            frame.pop("ball_roi", None)
        if ball.bbox_xyxy:
            l, t, r, b = ball.bbox_xyxy
            frame["ball"] = [(l + r)/2, (t + b)/2]
        with Image.open(BytesIO(base64.b64decode(frame["jpeg"], validate=True))) as image:
            sample_teams(image.convert("RGB"), players, ref["image_size"], excluded, samples)
    if not previews or len(seen) != len(review["frames"]):
        raise ValueError("Missing or repeated preview frame")
    if excluded - samples.keys():
        raise ValueError(f"Unknown excluded IDs: {sorted(excluded - samples.keys())}")
    assignments = cluster_teams(samples)
    teams = {k: record["team"] for k, record in assignments.items()}
    for key in excluded:
        assignments[key]["excluded"] = True
    save_json(out / "teams.json", assignments)
    states, events = Counter(), Counter()
    moments = []
    previous_controller = None
    frames = aligned_frames(run, ball_run, ref)
    with (out / "possession.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = None
        for row in possessions(frames, teams, excluded):
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            states[row["state"]] += 1
            if row["event"]:
                events[row["event"]] += 1
            if row["controller"] and row["controller"] != previous_controller:
                moments.append(row)
            if row["state"] != "TRACK_GAP":
                previous_controller = row["controller"]
            if row["frame_id"] in previews:
                previews[row["frame_id"]]["control"] = row
    review["teams"] = assignments
    review["moments"] = moments
    save_json(out / "moments.json", moments)
    save_review(out / "review.html", review)
    result = {"clip_id": ref["clip_id"], "players_run": run.name,
              "ball_run": (ball_run or run).name, "frames": sum(states.values()),
              "ball_detections": ball_count, "states": states, "events": events,
              "control_starts": len(moments),
              "tracks": Counter(team or "unknown" for k, team in teams.items() if k not in excluded),
              "excluded": sorted(excluded), "settings": {k: v for k, v in vars(config).items()
              if k.startswith(("CONTROL_", "PASS_", "TEAM_", "TORSO_"))}}
    save_json(out / "summary.json", result)
    return result
