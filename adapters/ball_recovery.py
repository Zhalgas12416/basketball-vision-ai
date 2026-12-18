"""Offline, image-backed recovery of missing basketball observations."""

from bisect import bisect_left
from dataclasses import replace
from math import dist

import cv2
import numpy as np

from configs import config
from .color_ball import color_scores


def _centre(row):
    l, t, r, b = row.bbox_xyxy
    return (l+r)/2, (t+b)/2


def _reach(dt, diameter):
    return diameter * (0.5 + config.COLOR_SPEED_DIAMETERS_S * dt)


def _peak(crop, origin, centre, radius, diameter):
    scores = color_scores(crop, diameter)  # (h, w)
    h, w = scores.shape
    # Convert response grid centres into original (u,v), including the moving crop offset.
    u = origin[0] + (np.arange(w) + 0.5) * crop.width / w
    v = origin[1] + (np.arange(h) + 0.5) * crop.height / h
    nearby = (u - centre[0])**2 + (v[:, None] - centre[1])**2 <= radius**2
    # A clipped flank of an object outside the search circle isn't a local peak.
    nearby &= scores == cv2.dilate(scores, np.ones((3, 3), np.uint8))
    _, score, _, (x, y) = cv2.minMaxLoc(scores, mask=nearby.astype(np.uint8))
    if x < 0 or y < 0:
        return None, 0.0
    return (float(u[x]), float(v[y])), min(1.0, score)


def recover_ball(rows, read_crop, diameter=config.BALL_DIAMETER_PX):
    """Return revised ball rows and a decision log. read_crop(row) gives RGB crop, (u0,v0).

    Only original detections can anchor a search. No labels or predicted boxes enter
    the output. The caller keeps the input cache as the online baseline.
    """
    rows = list(rows)
    if any(r.label != "basketball" or r.clip_id != rows[0].clip_id for r in rows) or any(
            b.frame_id <= a.frame_id or b.timestamp_s <= a.timestamp_s for a, b in zip(rows, rows[1:])):
        raise ValueError("Expected chronological basketball rows from a single clip")
    anchors = [i for i, row in enumerate(rows) if row.bbox_xyxy is not None]
    decisions = {}
    edges = {}
    result = rows.copy()
    for i, row in enumerate(rows):
        if row.bbox_xyxy is not None:
            continue
        log = decisions[row.frame_id] = {"reason": "no_anchor"}
        if not anchors:
            continue
        j = bisect_left(anchors, i)
        bridge = 0 < j < len(anchors)
        if bridge:
            a, b = rows[anchors[j-1]], rows[anchors[j]]
            span = b.timestamp_s - a.timestamp_s
            if span > config.RECOVERY_BRIDGE_S or dist(_centre(a), _centre(b)) > _reach(span, diameter):
                log["reason"] = "unsafe_bridge"
                continue
            alpha = (row.timestamp_s - a.timestamp_s) / span
            centre = tuple(x + alpha*(y-x) for x, y in zip(_centre(a), _centre(b)))
            radius = diameter * config.RECOVERY_RADIUS_DIAMETERS
            threshold = config.RECOVERY_BRIDGE_SCORE
        else:
            anchor = rows[anchors[0 if j == 0 else -1]]
            dt = abs(row.timestamp_s - anchor.timestamp_s)
            if dt > config.RECOVERY_EDGE_S:
                log["reason"] = "too_far_in_time"
                continue
            centre, radius = _centre(anchor), _reach(dt, diameter)
            threshold = config.RECOVERY_EDGE_SCORE

        crop, origin = read_crop(row)
        peak, score = _peak(crop, origin, centre, radius, diameter)
        log.update(centre=centre, radius=radius, peak=peak, score=score)
        if peak is None or score < threshold:
            log["reason"] = "weak_evidence"
            continue
        x, y = peak
        d = diameter / 2
        candidate = replace(row, source="fallback", confidence=score,
                            bbox_xyxy=(x-d, y-d, x+d, y+d))
        if bridge:
            result[i] = candidate
            log["reason"] = "bridge"
        else:
            # A single distant orange patch can be a shoe or wall marking.
            # Require motion between two adjacent, independently supported peaks.
            log["reason"] = "unpaired"
            edges[i] = candidate
            if i-1 in edges:
                prev = edges[i-1]
                step = row.timestamp_s - prev.timestamp_s
                motion = dist(_centre(prev), peak)
                if (step <= config.RECOVERY_PAIR_S and
                        diameter * config.RECOVERY_MIN_MOTION_DIAMETERS <= motion <= _reach(step, diameter)):
                    result[i-1], result[i] = prev, candidate
                    decisions[prev.frame_id]["reason"] = log["reason"] = "edge_pair"
    return result, decisions
