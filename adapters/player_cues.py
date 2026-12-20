"""Causal player cues. Scores express support, not calibrated probabilities."""

import math

import numpy as np


def uniform_support(rgb, boxes):
    """Compare shirt and shorts in an H x W x 3 RGB raster for N native xyxy boxes."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB")
    height, width = rgb.shape[:2]
    scores = []
    for x, y, r, b in boxes:
        w, h = r-x, b-y
        if w < 12 or h < 40 or x < 0 or y < 0 or r > width or b > height:
            scores.append(None)
            continue
        band = rgb[:, round(x+.25*w):round(x+.75*w)]
        top, shorts = [
            np.median(band[round(y+lo*h):round(y+hi*h)], axis=(0, 1))
            for lo, hi in ((.20, .44), (.50, .62))
        ]
        # Normalize chroma against illumination while damping noise on black fabric.
        a, c = [(p-p.mean()) / max(40., p.max()) for p in (top, shorts)]
        strength = min(1., (np.ptp(a)+np.ptp(c)) / .85)
        difference = np.linalg.norm(a-c) + .5*abs(top.mean()-shorts.mean())/255.
        agreement = math.exp(-3.*difference)
        scores.append(float(.1 + agreement*(.4+.5*strength)))
    return scores


class MotionSupport:
    """Estimate relative movement in player heights per second, once per frame."""

    def __init__(self):
        self.time = None
        self.previous = {}
        self.history = {}

    def update(self, timestamp_s, ids, boxes):
        """Align N motion cues to N IDs. Missing tracks require fresh evidence."""
        if not math.isfinite(timestamp_s) or (self.time is not None and timestamp_s <= self.time):
            raise ValueError("Expected increasing finite presentation times")
        valid = [key for key in ids if key is not None]
        if len(set(valid)) != len(valid) or len(ids) != len(boxes):
            raise ValueError("Expected aligned boxes and distinct track IDs")
        current = {}
        for key, (x, y, r, b) in zip(ids, boxes):
            if key is not None and r > x and b > y and np.isfinite([x,y,r,b]).all():
                current[key] = (np.array([(x+r)/2, (y+b)/2]), b-y)

        dt = timestamp_s-self.time if self.time is not None else 0.
        steps = {}
        if 0 < dt <= .5:
            for key, (center, h) in current.items():
                if key in self.previous:
                    last, old_h = self.previous[key]
                    if .6 <= old_h/h <= 1.6:
                        steps[key] = center-last
        # A majority of shared tracks must agree before subtracting camera motion.
        shift = np.zeros(2)
        if len(steps) >= 3:
            offsets = np.array(list(steps.values()))
            median = np.median(offsets, axis=0)
            heights = np.array([current[k][1] for k in steps])
            close = np.linalg.norm(offsets-median, axis=1) < .06*heights
            if close.sum() > len(steps)/2:
                shift = np.median(offsets[close], axis=0)

        history, scores = {}, {}
        for key, delta in steps.items():
            h = (current[key][1]+self.previous[key][1])/2
            path = [(t, point) for t, point in self.history.get(key, [(self.time, np.zeros(2))])
                    if timestamp_s-t <= .5+1e-8]
            now = path[-1][1]+delta-shift
            path.append((timestamp_s, now))
            history[key] = path
            span = timestamp_s-path[0][0]
            if span >= .15-1e-8:
                speed = np.linalg.norm(now-path[0][1])/(span*h)
                if speed <= 5.:
                    scores[key] = float(.25+.75*min(1., speed/.8))
        self.previous, self.history, self.time = current, history, timestamp_s
        return [scores.get(key) for key in ids]
