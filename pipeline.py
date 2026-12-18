"""A fixed-camera trial. Each primary tracker yields (VideoFrame, observations)."""

from collections import Counter
from contextlib import ExitStack
import csv
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from adapters.ball_detector import merge_ball
from adapters.track_cache import read_tracks, write_tracks
from configs.config import BALL_MIN_CONFIDENCE, PREVIEW_HZ
from geometry.court_homography import foot_points, project_points
from visualization.review import review_file, save_overlay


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
