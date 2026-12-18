"""Compare a track cache with sparse, manually labelled image coordinates."""

import csv
from io import StringIO
from math import dist, isfinite
from statistics import median


def compare_ball(cache, labels, tolerance_px):
    """Score the primary alone and the complete pipeline on identical labels."""
    from .base_tracker import Observation
    from .track_cache import read_tracks

    def primary():
        for row in read_tracks(cache):
            # A fallback is invoked only when the primary failed the acceptance gate.
            if row.source == "fallback":
                yield Observation(row.clip_id, row.frame_id, row.timestamp_s,
                                  "basketball", None, "missing")
            else:
                yield row

    text = labels.read()
    return {"primary": evaluate_ball(primary(), StringIO(text), tolerance_px),
            "combined": evaluate_ball(read_tracks(cache), StringIO(text), tolerance_px)}


def evaluate_ball(observations, labels, tolerance_px=16.0):
    """Score only listed frames. Two empty coordinates mean confirmed absence."""
    if not isfinite(tolerance_px) or tolerance_px <= 0:
        raise ValueError("Use a positive finite tolerance in pixels")
    truth = {}
    reader = csv.DictReader(labels)
    if reader.fieldnames != ["clip_id", "frame_id", "u", "v"]:
        raise ValueError("Expected CSV header clip_id,frame_id,u,v")
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"Expected four fields on CSV line {reader.line_num}")
        key = row["clip_id"].strip(), int(row["frame_id"])
        if not key[0] or key[1] < 0 or key in truth:
            raise ValueError(f"Invalid or repeated label for {key}")
        u, v = row["u"].strip(), row["v"].strip()
        point = None if not u and not v else (float(u), float(v))
        if point and not all(isfinite(x) and x >= 0 for x in point):
            raise ValueError(f"Invalid centre for {key}")
        truth[key] = point
    if not truth:
        raise ValueError("Provide at least one labelled frame")

    seen = set()
    hits = missing = misplaced = false_alarms = absent = 0
    errors = []
    for obs in observations:
        key = obs.clip_id, obs.frame_id
        if obs.label != "basketball" or key not in truth:
            continue
        if key in seen:
            raise ValueError(f"Multiple basketball rows for {key}")
        seen.add(key)
        box = obs.bbox_xyxy
        if truth[key] is None:
            absent += 1
            false_alarms += int(box is not None)
        elif box is None:
            missing += 1
        else:
            x1, y1, x2, y2 = box
            error = dist(truth[key], ((x1 + x2) / 2, (y1 + y2) / 2))
            errors.append(error)
            if error <= tolerance_px:
                hits += 1
            else:
                misplaced += 1
    if len(seen) != len(truth):
        raise ValueError(f"No basketball row for {min(truth.keys() - seen)}. Check the clip and stride")
    return {"tolerance_px": tolerance_px, "visible": hits + misplaced + missing,
            "hits": hits, "misplaced": misplaced, "missing": missing,
            "median_detected_error_px": median(errors) if errors else None,
            "absent": absent, "false_alarms": false_alarms}
