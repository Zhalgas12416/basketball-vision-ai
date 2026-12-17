"""Fit a fixed-camera plane from exported, full-resolution floor landmarks."""

from math import isfinite

import numpy as np

from .court_homography import estimate_homography, invert_homography, reprojection_errors


def _pair(values, name):
    point = np.asarray(values, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError(f"{name} needs two finite numbers")
    return point


def fit_calibration(spec):
    """Return a JSON-ready model. Reserve check=true rows strictly for evaluation."""
    if not isinstance(spec, dict):
        raise ValueError("Expected a landmark object")
    for field in ("clip_id", "units"):
        if not isinstance(spec.get(field), str) or not spec[field].strip():
            raise ValueError(f"Missing {field}")
    if type(spec.get("frame_id")) is not int or spec["frame_id"] < 0:
        raise ValueError("frame_id must be a nonnegative integer")
    time = spec.get("timestamp_s")
    if type(time) not in (int, float) or not isfinite(time) or time < 0:
        raise ValueError("timestamp_s must be finite and nonnegative")
    image = _pair(spec.get("image_size"), "image_size")
    size = _pair(spec.get("court_size"), "court_size")
    if (image <= 0).any() or (image != np.floor(image)).any() or (size <= 0).any():
        raise ValueError("Use positive image pixel counts and positive court dimensions")
    if "region" in spec:
        region = np.asarray(spec["region"], dtype=float)
        if (region.shape != (4,) or not np.isfinite(region).all() or
                (region[:2] < 0).any() or (region[2:] > size).any() or
                (region[2:] <= region[:2]).any()):
            raise ValueError("region must be a positive rectangle inside the floor grid")

    rows = spec.get("landmarks")
    if not isinstance(rows, list) or len(rows) < 4:
        raise ValueError("At least four fit landmarks are required")
    xy, uv, checks = [], [], []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str) or not row["name"].strip():
            raise ValueError("Give each landmark a name")
        floor = _pair(row.get("xy"), "xy")
        pixel = _pair(row.get("uv"), "uv")
        if (floor < 0).any() or (floor > size).any():
            raise ValueError(f"{row['name']} is outside the selected floor area")
        if (pixel < 0).any() or (pixel >= image).any():
            raise ValueError(f"{row['name']} is outside the reference frame")
        if type(row.get("check", False)) is not bool:
            raise ValueError("check must be true or false")
        xy.append(floor)
        uv.append(pixel)
        checks.append(row.get("check", False))

    xy, uv = np.asarray(xy), np.asarray(uv)          # (N, 2) in floor units and pixels
    check = np.asarray(checks)                       # (N,) held-out flags
    for points in (xy, uv):
        if len(np.unique(points, axis=0)) != len(points):
            raise ValueError("Use distinct points for fitting and checking")
    forward = estimate_homography(xy[~check], uv[~check])  # (3, 3) floor to pixels
    reverse = invert_homography(forward)
    # A floor rectangle in view cannot cross the camera's horizon.
    x, y = size
    corners = np.array([[0, 0, 1], [x, 0, 1], [x, y, 1], [0, y, 1]])
    w = corners @ forward[2]
    if w.min() <= 0 <= w.max():
        raise ValueError("Floor crosses the horizon. Check landmark ordering and dimensions")

    errors = reprojection_errors(xy, uv, forward)     # (N,) in px
    floor_errors = reprojection_errors(uv, xy, reverse)
    return {
        "reference": spec,
        "court_to_image": forward.tolist(),
        "image_to_court": reverse.tolist(),
        "fit_rms_px": float(np.sqrt(np.mean(errors[~check] ** 2))),
        "check_rms_px": float(np.sqrt(np.mean(errors[check] ** 2))) if check.any() else None,
        "residuals": [
            {"name": row["name"], "check": bool(test), "error_px": float(e), "error_floor": float(d)}
            for row, test, e, d in zip(rows, check, errors, floor_errors)
        ],
    }
