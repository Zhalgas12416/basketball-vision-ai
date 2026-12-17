"""Short, manually seeded tracks for inspecting fixed-camera footage on CPU."""

from math import ceil, floor
from numbers import Integral, Real

import cv2
import numpy as np

from .base_tracker import Observation


def _seed(gray, box):
    """Round fractional edges outwards, keeping [x1, x2) and [y1, y2) slices."""
    height, width = gray.shape
    edges = np.asarray(box, dtype=float)
    if edges.shape != (4,) or not np.isfinite(edges).all():
        raise ValueError("A seed requires four finite pixel edges")
    x1, y1, x2, y2 = edges
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Seed must have positive area and lie within the frame")
    x, y = floor(x1), floor(y1)
    patch = gray[y:ceil(y2), x:ceil(x2)].copy()          # (h, w)
    # Flat patches make normalized correlation undefined or too sensitive to noise.
    if min(patch.shape) < 2 or patch.std() < 3.0:
        raise ValueError("Seed needs a textured patch of at least 2 by 2 pixels")
    return patch, x, y


def _match(gray, patch, x, y, radius):
    h, w = patch.shape
    # Exact repeats can score slightly below 1.0 after floating-point rounding.
    if np.array_equal(gray[y:y + h, x:x + w], patch):
        return x, y, 1.0
    left, top = max(0, x - radius), max(0, y - radius)
    search = gray[top:y + h + radius, left:x + w + radius]  # clips at right and bottom
    scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
    # Prefer the previous position on ties, e.g. repeated patterns on the court.
    current = float(scores[y - top, x - left])
    if current >= score - 1e-6:
        return x, y, current
    return left + dx, top + dy, score


def track_players(frames, clip_id, seeds, *, min_score=0.65, search_radius=48):
    """Yield (frame, player rows) from first-frame {track_id: xyxy} annotations.

    Each fixed template can translate by search_radius pixels per sampled frame.
    Correlation is a match score, not a calibrated probability. Scale changes,
    similar uniforms and occlusion can break a track. Lost IDs are never reused.
    """
    if isinstance(min_score, bool) or not isinstance(min_score, Real) or not 0 <= min_score <= 1:
        raise ValueError("min_score must be in [0, 1]")
    if (isinstance(search_radius, bool) or not isinstance(search_radius, Integral)
            or search_radius < 0):
        raise ValueError("search_radius must be a nonnegative integer")
    if not isinstance(seeds, dict) or any(not isinstance(k, str) or not k.strip() for k in seeds):
        raise ValueError("Expected a dictionary of nonempty track IDs to xyxy boxes")

    active = {}
    frame_size = None
    for frame in frames:
        first = frame_size is None
        if first:
            frame_size = frame.image.size
        elif frame.image.size != frame_size:
            raise ValueError("The frame size changed during tracking")
        if first or active:
            gray = np.asarray(frame.image.convert("L"))  # (height, width)
        if first:
            active = {key: _seed(gray, box) for key, box in seeds.items()}

        rows = []
        for key, (patch, x, y) in list(active.items()):
            score = None
            if not first:
                x, y, score = _match(gray, patch, x, y, search_radius)
                if score <= 0 or score < min_score:
                    del active[key]
                    continue
                active[key] = patch, x, y
            h, w = patch.shape
            rows.append(Observation(
                clip_id, frame.frame_id, frame.timestamp_s, "player", (x, y, x + w, y + h),
                "manual" if first else "template", confidence=score, temp_track_id=key,
            ))
        yield frame, rows
