"""Pyramidal Lucas–Kanade tracking for short, manually initialized player tracks."""

import cv2
import numpy as np

from .base_tracker import Observation


def _torso(gray, box):
    """Inset from the silhouette to avoid the floor, legs and nearby players."""
    x, y, r, b = box
    w, h = r - x, b - y
    left, top = round(x + .18 * w), round(y + .09 * h)
    patch = gray[top:round(y + .61 * h), left:round(x + .82 * w)]
    return patch, (left, top)


def _motion(previous, current, box):
    """Estimate a translation and scale from consistent feature pairs."""
    patch, origin = _torso(previous, box)
    points = cv2.goodFeaturesToTrack(patch, 48, .01, max(2, patch.shape[1] / 12))
    if points is None or len(points) < 4:
        return None

    # Crop both images at the same origin before building the optical-flow pyramids.
    # The window includes enough context for small displacements at the edges.
    x, y, r, b = box
    margin = max(24, round((r - x) * .55))
    u, v = max(0, int(x) - margin), max(0, int(y) - margin)
    roi = np.s_[v:int(b) + margin, u:int(r) + margin]
    src, dst = previous[roi], current[roi]
    points += np.float32(origin) - [u, v]  # (N, 1, 2) local pixel centres
    lk = dict(winSize=(21, 21), maxLevel=3)
    nxt, ok, error = cv2.calcOpticalFlowPyrLK(src, dst, points, None, **lk)
    back, reverse_ok, _ = cv2.calcOpticalFlowPyrLK(dst, src, nxt, None, **lk)
    roundtrip = np.linalg.norm(back - points, axis=2)  # (N, 1)
    good = (ok & reverse_ok).astype(bool) & (roundtrip < 1.5) & (error < 24)
    shifts = (nxt - points)[good]                    # (M, 2)
    if len(shifts) < 4:
        return None
    median = np.median(shifts, axis=0)                # (2,)
    distances = np.linalg.norm(shifts - median, axis=1)
    keep = distances <= max(2, .05 * (r - x))
    inliers = shifts[keep]
    if len(inliers) < max(4, .3 * len(points)) or np.linalg.norm(median) > margin:
        return None
    # Estimate scale from well-separated pairs to reduce sensitivity to jitter.
    old, new = points[good][keep], nxt[good][keep]    # each (K, 2)
    i, j = np.triu_indices(len(old), 1)
    before = np.linalg.norm(old[i] - old[j], axis=1)
    after = np.linalg.norm(new[i] - new[j], axis=1)
    wide = before > .2 * (b - y)
    scale = 1.0
    if wide.sum() >= 8:
        change = np.median(after[wide] / before[wide]) - 1
        scale += .72 * np.clip(change, -.03, .03)
    anchor = np.tile(np.median(old, axis=0) + [u, v], 2)
    delta = np.tile(np.median(inliers, axis=0), 2)
    return (box - anchor) * scale + anchor + delta, len(inliers) / len(points)


def _jersey(image, box, padding):
    """Sample the jersey or a wider strip around it at a three-pixel stride."""
    x, y, r, b = box
    w, h = r - x, b - y
    u, v = max(0, round(x - padding * w)), round(y + .22 * h)
    bounds = (u, v, min(image.width, round(r + padding * w)), round(y + .6 * h))
    rgb = np.asarray(image.crop(bounds).convert("RGB"))   # (H, W, 3)
    return rgb[::3, ::3], u


def _recenter(image, box, color):
    """Limit horizontal drift using a soft match to the initial jersey colour."""
    patch, left = _jersey(image, box, .3)
    distance_sq = np.mean((patch - color) ** 2, axis=2)    # (H, W)
    weights = np.exp(-.5 * distance_sq / 32**2).sum(axis=0)
    columns = left + np.arange(len(weights)) * 3
    offset = np.average(columns, weights=weights) - (box[0] + box[2]) / 2
    if abs(offset) > .1 * (box[2] - box[0]):
        box += np.tile([np.clip(offset * .18, -4, 4), 0], 2)
    return box


def track_flow(frames, clip_id, seeds):
    """Yield (frame, observations) using xyxy seeds, dropping lost tracks.

    The score is the fraction of points supporting the translation. Similar
    uniforms can still cause identity switches and feet are only estimated.
    """
    if not isinstance(seeds, dict) or any(not isinstance(k, str) or not k.strip() for k in seeds):
        raise ValueError("Expected a dictionary of nonempty track IDs to xyxy boxes")
    previous, size = None, None
    active = {}
    for frame in frames:
        first = size is None
        if first:
            size = frame.image.size
        elif size != frame.image.size:
            raise ValueError("The frame size changed during tracking")
        gray = np.asarray(frame.image.convert("L")) if first or active else None
        if first:
            for key, edges in seeds.items():
                box = np.asarray(edges, dtype=float)
                if (box.shape != (4,) or not np.isfinite(box).all() or (box[:2] < 0).any()
                        or (box[2:] > size).any() or (box[2:] - box[:2] < 12).any()):
                    raise ValueError("Seed needs an in-frame box at least 12 pixels on each side")
                patch, _ = _torso(gray, box)
                if patch.std() < 3:
                    raise ValueError("Seed needs a textured torso")
                jersey, _ = _jersey(frame.image, box, -.2)
                color = np.median(jersey, axis=(0, 1))  # (3,) RGB
                active[key] = box, np.median(patch), color

        rows = []
        for key, (box, brightness, color) in list(active.items()):
            score = None
            if not first:
                match = _motion(previous, gray, box)
                if match is None:
                    del active[key]
                    continue
                box, score = match
                if (box[:2] < 0).any() or (box[2:] > size).any() or (box[2:] - box[:2] < 8).any():
                    del active[key]
                    continue
                box = _recenter(frame.image, box, color)
                if (box[:2] < 0).any() or (box[2:] > size).any():
                    del active[key]
                    continue
                # A different jersey or the floor can supply a coherent flow, too.
                patch, _ = _torso(gray, box)
                if abs(np.median(patch) - brightness) > 55 or patch.std() < 3:
                    del active[key]
                    continue
                active[key] = box, brightness, color
            rows.append(Observation(clip_id, frame.frame_id, frame.timestamp_s, "player",
                                    box, "manual" if first else "flow", score, key))
        previous = gray
        yield frame, rows
