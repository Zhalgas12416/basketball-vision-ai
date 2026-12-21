"""Opt-in retry after failed team prototype initialization."""

from collections import defaultdict

import numpy as np

from identification.robust_team_prototypes import discover
from identification.team_prototypes import classify


MAX_ADDITIONAL_FRAMES = 4
MIN_SEPARATION = .36
MIN_DISTANCE_MARGIN = .20
MAX_RELATIVE_DISTANCE = .65
MIN_TRACKS_PER_TEAM = 2


def contemporaneous_support(rows, spec, centers):
    separation = np.linalg.norm(centers[0] - centers[1])
    if separation < MIN_SEPARATION:
        return False
    per_frame = defaultdict(lambda: (set(), set()))
    for row in rows:
        vector = row["vectors"][spec]
        if vector is None:
            continue
        a, b = np.linalg.norm(centers - vector, axis=1)
        if abs(a - b) >= MIN_DISTANCE_MARGIN * separation and min(a, b) <= MAX_RELATIVE_DISTANCE * separation:
            per_frame[row["timestamp_s"]][int(b < a)].add(row["temp_track_id"])
    return any(min(map(len, tracks)) >= MIN_TRACKS_PER_TEAM for tracks in per_frame.values())


def classify_with_calibration_retry(rows, **settings):
    """Preserve the original output through the first timestamp with a supported fit."""
    baseline = classify(rows, **settings)
    if not baseline or baseline[0]["prototypes"] is not None:
        return baseline
    flagged = [r for r in rows if r["calibration"]]
    if not flagged:
        return baseline
    end = max(r["timestamp_s"] for r in flagged)
    later = sorted({r["timestamp_s"] for r in rows if r["timestamp_s"] > end})
    spec = settings["region"], settings["space"]
    for stamp in later[:MAX_ADDITIONAL_FRAMES]:
        calibration = [r for r in rows if r["active"] and (r["calibration"] or end < r["timestamp_s"] <= stamp)]
        fitted = discover(calibration, spec, settings["method"], settings["aggregation"])
        if fitted[0] is None or not contemporaneous_support(calibration, spec, fitted[0]):
            continue
        suffix = [r for r in rows if r["timestamp_s"] > stamp]
        tail = classify(suffix, **dict(settings, discover_fn=lambda *_: fitted))
        return [r for r in baseline if r["timestamp_s"] <= stamp] + tail
    return baseline
