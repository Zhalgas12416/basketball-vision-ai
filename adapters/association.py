"""Assign temporary IDs to independent player detections in a single clip."""

from dataclasses import replace
from math import isfinite
from numbers import Real

import numpy as np


def _matches(active, boxes, now):
    """Rank plausible pairs, then consume each track and each detection once."""
    edges = []
    sizes = boxes[:, 2:] - boxes[:, :2]            # (N, 2) widths and heights
    centers = boxes[:, :2] + sizes / 2             # (N, 2) pixel centres
    for key, (last, time, velocity) in active.items():
        dt = now - time
        size = last[2:] - last[:2]                 # (2,)
        delta = centers - (last[:2] + size / 2)
        shift = velocity * dt                      # (2,) pixels since the last sighting
        predicted = last.reshape(2, 2) + shift
        lo = np.maximum(boxes[:, :2], predicted[0])
        hi = np.minimum(boxes[:, 2:], predicted[1])
        overlap = np.maximum(hi - lo, 0).prod(axis=1)
        iou = overlap / (size.prod() + sizes.prod(axis=1) - overlap)

        # Scale distances by player height so near and far boxes can share gates.
        height = size[1]
        distance = np.linalg.norm(delta - shift, axis=1) / height
        travel = np.linalg.norm(delta, axis=1) / height
        similar = ((sizes >= size / 2) & (sizes <= size * 2)).all(axis=1)
        valid = similar & (distance <= 0.55 + dt) & (travel <= 0.45 + 4 * dt)
        costs = 1 - iou + distance + 0.25 * dt      # (N,) prefer a recent match
        edges.extend((costs[j], key, j) for j in np.flatnonzero(valid))

    used = set()
    matched = {}
    for _, key, j in sorted(edges):
        if key not in used and j not in matched:
            matched[j] = key
            used.add(key)
    return matched


def associate_players(frames_with_rows, *, max_gap_s=0.4):
    """Yield original frames and rows, adding D1, D2, ... to unlabelled players.

    Motion is in pixels per second. A gap keeps an ID eligible for matching
    without emitting an interpolated observation. Greedy motion matching can
    still swap identities during a close interaction or a camera cut.
    """
    if (isinstance(max_gap_s, bool) or not isinstance(max_gap_s, Real)
            or not isfinite(max_gap_s) or max_gap_s < 0):
        raise ValueError("max_gap_s must be finite and nonnegative")
    active = {}  # ID -> (last observed box, timestamp, velocity)
    reserved = set()
    next_id = 1
    previous = -1
    clip_id = None
    for frame, detections in frames_with_rows:
        now = frame.timestamp_s
        if not isfinite(now) or now < 0 or now <= previous:
            raise ValueError("Frame timestamps must be finite, nonnegative and increasing")
        previous = now
        rows = list(detections)
        indices = []
        for i, row in enumerate(rows):
            if clip_id is None:
                clip_id = row.clip_id
            if (row.clip_id != clip_id or row.frame_id != frame.frame_id
                    or abs(row.timestamp_s - now) > 1e-6):
                raise ValueError("Detection belongs to a different clip, frame or timestamp")
            if row.label != "player":
                continue
            if row.temp_track_id is None:
                indices.append(i)
            else:
                reserved.add(row.temp_track_id)
        active = {k: v for k, v in active.items()
                  if now - v[1] <= max_gap_s + 1e-9 and k not in reserved}
        # Sorting before assignment makes ties independent of the detector order.
        indices.sort(key=lambda i: rows[i].bbox_xyxy)
        boxes = np.array([rows[i].bbox_xyxy for i in indices]).reshape(-1, 4)
        matched = _matches(active, boxes, now) if indices else {}
        for j, i in enumerate(indices):
            if j in matched:
                key = matched[j]
                last, time, velocity = active[key]
                measured = (boxes[j] - last).reshape(2, 2).mean(axis=0) / (now - time)
                velocity = 0.7 * measured + 0.3 * velocity
            else:
                while f"D{next_id}" in reserved:
                    next_id += 1
                key = f"D{next_id}"
                next_id += 1
                velocity = np.zeros(2)
            active[key] = (boxes[j], now, velocity)
            rows[i] = replace(rows[i], temp_track_id=key)
        yield frame, rows
