"""A fixed-camera trial. Each primary tracker yields (VideoFrame, observations)."""

import base64
from collections import Counter
from contextlib import ExitStack
import csv
from dataclasses import replace
from io import BytesIO
from itertools import groupby
import json
from pathlib import Path

import numpy as np
from PIL import Image

from adapters.ball_detector import merge_ball
from adapters.track_cache import read_tracks, write_tracks
from configs.config import BALL_MIN_CONFIDENCE, PERSON_MIN_SCORE, PREVIEW_HZ
from geometry.court_homography import foot_points, project_points
from visualization.review import read_review, review_file, save_overlay, save_review


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def player_positions(rows, model):
    """Keep ball and hoop centres out of the floor projection."""
    players = [row for row in rows if row.label == "player"]
    if not players:
        return []
    feet = foot_points([p.bbox_xyxy for p in players])      # (N, 2) image pixels
    xy = project_points(feet, model["image_to_court"])      # (N, 2) floor coordinates
    return [
        {"id": p.temp_track_id, "box": p.bbox_xyxy, "score": p.confidence,
         "foot": uv.tolist(), "xy": point.tolist(), "source": p.source}
        for p, uv, point in zip(players, feet, xy)
    ]


def export_positions(cache, model, csv_path):
    """Reproject the original boxes after changing calibration, without decoding video."""
    ref = model["reference"]
    original = Path(cache).with_name("calibration.json")
    if original.is_file():
        saved = json.loads(original.read_text(encoding="utf-8")).get("reference", {})
        for key in ("image_size", "clip_id", "frame_id", "timestamp_s"):
            if saved.get(key) != ref[key]:
                raise ValueError(f"Cache reference mismatch for {key}")
    bounds = ref.get("region", [0, 0, *ref["court_size"]])
    count = 0
    with Path(csv_path).open("w", newline="", encoding="utf-8") as stream:
        out = csv.writer(stream)
        out.writerow(["clip_id", "frame_id", "timestamp_s", "temp_track_id", "source",
                      "score", "foot_u", "foot_v", "X", "Y", "units", "inside_region"])
        for frame_id, group in groupby(read_tracks(cache), key=lambda r: r.frame_id):
            rows = list(group)
            if any(row.clip_id != ref["clip_id"] for row in rows):
                raise ValueError("Track cache and calibration refer to different clips")
            for p in player_positions(rows, model):
                x, y = p["xy"]
                inside = bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3]
                out.writerow([ref["clip_id"], frame_id, rows[0].timestamp_s, p["id"],
                              p["source"], p["score"], *p["foot"], x, y, ref["units"], inside])
                count += 1
    return count


def retrack_players(run, output, max_gap_s, *, appearance=False):
    """Replay stored person boxes without changing the detector or loading footage."""
    from adapters.association import associate_players
    from adapters.video import VideoFrame

    model = json.loads((run / "calibration.json").read_text(encoding="utf-8"))
    ref = model["reference"]
    review = read_review(run / "review.html")
    original = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    tracker = original["settings"]["tracker"]
    if tracker not in ("yolox", "sam"):
        raise ValueError("Expected a YOLOX or SAM tracking run")
    if review["clip_id"] != ref["clip_id"] or review["image_size"] != ref["image_size"]:
        raise ValueError("Preview does not match calibration")
    previews = {f["id"]: f for f in review["frames"]}
    association = {"max_gap_s": max_gap_s}
    stats = {"frames": 0, "frames_with_players": 0, "player_observations": Counter(),
             "original_ids": len(original["player_observations"]),
             "settings": {"tracker": tracker, "replayed_from": run.name, "association": association}}
    if tracker == "yolox":
        stats["settings"]["person_score"] = original["settings"].get("person_score", PERSON_MIN_SCORE)

    def proposals():
        previous = -1
        for index, group in groupby(read_tracks(run / "tracks.parquet"), lambda r: r.frame_id):
            rows = list(group)
            time = rows[0].timestamp_s
            if (index <= previous or any(r.clip_id != ref["clip_id"] for r in rows)
                    or sum(r.label == "basketball" for r in rows) != 1):
                raise ValueError("Expected ordered frames from one clip with a ball row per frame")
            previous = index
            for i, r in enumerate(rows):
                if r.label != "player":
                    continue
                if r.source != tracker:
                    raise ValueError("Inconsistent player detector in cache")
                # Old SAM caches have chunk-local IDs. Discard previously assigned D IDs.
                if tracker != "sam" or not (r.temp_track_id or "").startswith("sam-"):
                    rows[i] = replace(r, temp_track_id=None)
            image = None
            if appearance and index in previews:
                jpeg = base64.b64decode(previews[index]["jpeg"], validate=True)
                with Image.open(BytesIO(jpeg)) as cached:
                    image = cached.convert("RGB")
            yield VideoFrame(index, time, image), rows

    def revised():
        for frame, rows in associate_players(
                proposals(), max_gap_s=max_gap_s, link_sam=tracker == "sam", metrics=association,
                appearance=appearance, source_size=ref["image_size"],
                kit_min_score=stats["settings"].get("person_score", 0.0)):
            people = [r for r in rows if r.label == "player"]
            stats["frames"] += 1
            stats["frames_with_players"] += bool(people)
            stats["player_observations"].update(r.temp_track_id for r in people)
            preview = previews.pop(frame.frame_id, None)
            if preview is not None:
                if (abs(preview["t"]-frame.timestamp_s) > 1e-6 or
                        [tuple(p["box"]) for p in preview["players"]] != [r.bbox_xyxy for r in people]):
                    raise ValueError("Preview and cached player measurements differ")
                preview["players"] = player_positions(people, model)
            yield from rows
        if previews or stats["frames"] != original["frames"]:
            raise ValueError("Incomplete tracking cache or preview timeline")

    cache = output / "tracks.parquet"
    stats["rows"] = write_tracks(cache, revised())
    stats["positions"] = export_positions(cache, model, output / "positions.csv")
    stats["preview_frames"] = len(review["frames"])
    review["tracker"] = f"{tracker} / reassigned player IDs"
    if appearance:
        review["tracker"] += " with jersey appearance"
    save_review(output / "review.html", review)
    save_json(output / "calibration.json", model)
    save_json(output / "summary.json", stats)
    return stats


def run_trial(tracked, model, output, *, detect_ball=None, settings=None,
              ball_threshold=BALL_MIN_CONFIDENCE, dynamic_crop=None):
    """Consume an ordered stream, retaining just one frame and one Parquet batch."""
    ref = model["reference"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    stats = {"frames": 0, "frames_with_players": 0, "preview_frames": 0,
             "ball_sources": Counter(), "player_observations": Counter(), "frames_with_hoop": 0,
             "settings": settings or {}, "ball_threshold": ball_threshold}

    def observations(append):
        last_frame, last_time = -1, -1
        next_preview = ref["timestamp_s"]
        for frame, primary in tracked:
            index, time = frame.frame_id, frame.timestamp_s
            first = stats["frames"] == 0
            if list(frame.image.size) != ref["image_size"]:
                raise ValueError("Source frame size differs from the reference")
            if first:
                if index != ref["frame_id"] or abs(time - ref["timestamp_s"]) > 1e-6:
                    raise ValueError("The first decoded frame does not match the landmark frame/time")
                stats.update(first_id=index, first_s=time)
            if index <= last_frame or time <= last_time:
                raise ValueError("Expected strictly increasing frame IDs and timestamps")
            last_frame, last_time = index, time
            if dynamic_crop is not None and frame.ball_roi is None:
                # SAM already planned its input chunk. CPU-only detectors plan one frame.
                frame, = dynamic_crop.plan((frame,))

            # The fallback only sees frames for which no primary ball survived.
            def fallback(clip_id, _index, _time):
                return detect_ball(clip_id, frame)

            rows = merge_ball(ref["clip_id"], index, time, primary,
                              fallback if detect_ball is not None else None,
                              min_confidence=ball_threshold)
            for row in rows:
                if row.bbox_xyxy and (row.bbox_xyxy[2] > frame.image.width or
                                      row.bbox_xyxy[3] > frame.image.height):
                    raise ValueError(f"Box outside the raster at frame {index}")
                if row.mask_rle and row.mask_rle["size"] != [frame.image.height, frame.image.width]:
                    raise ValueError(f"Mask size differs from the frame at {index}")
            ball = rows[-1]
            if dynamic_crop is not None:
                trace.writerow([index, time, dynamic_crop.mode, *frame.ball_roi, ball.source])
                dynamic_crop.observe(ball)
            hoops = [r.bbox_xyxy for r in rows if r.label == "hoop"]
            stats["frames_with_hoop"] += bool(hoops)
            player_ids = [r.temp_track_id for r in rows if r.label == "player"]
            stats["frames"] += 1
            stats["frames_with_players"] += bool(player_ids)
            stats["ball_sources"][ball.source] += 1
            stats["player_observations"].update(i or "unassigned" for i in player_ids)
            stats.update(last_id=index, last_s=time)
            if time + 1e-8 >= next_preview:
                players = player_positions(rows, model)
                center = None
                if ball.bbox_xyxy is not None:
                    center = np.asarray(ball.bbox_xyxy).reshape(2, 2).mean(axis=0).tolist()
                if first:
                    save_overlay(output / "overlay.png", frame.image, model, players, center)
                append(frame, players, center, hoops=hoops, ball_source=ball.source,
                       ball_roi=frame.ball_roi)
                stats["preview_frames"] += 1
                # Use source time, so timestamp gaps never speed up playback.
                slot = int((time - ref["timestamp_s"]) * PREVIEW_HZ + 1e-7)
                next_preview = ref["timestamp_s"] + (slot + 1) / PREVIEW_HZ
            yield from rows
        if not stats["frames"]:
            raise ValueError("No frames in this interval")

    cache = output / "tracks.parquet"
    tracker = "demo" if stats["settings"].get("synthetic") else stats["settings"].get("tracker", "template")
    with ExitStack() as stack:
        append = stack.enter_context(review_file(output / "review.html", ref, tracker))
        if dynamic_crop is not None:
            trace = csv.writer(stack.enter_context(
                (output / "ball_crops.csv").open("w", newline="", encoding="utf-8")))
            trace.writerow(["frame_id", "timestamp_s", "mode", "left", "top", "right", "bottom", "source"])
        stats["rows"] = write_tracks(cache, observations(append))
    stats["positions"] = export_positions(cache, model, output / "positions.csv")
    save_json(output / "calibration.json", model)
    save_json(output / "summary.json", stats)
    return stats
