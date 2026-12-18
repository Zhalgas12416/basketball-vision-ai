"""Optional CPU fallback for a dark orange ball in a fixed or moving crop."""

import cv2
import numpy as np

from configs import config
from .base_tracker import Observation


def _response(rgb, kernel):
    red, green, _ = cv2.split(rgb.astype(np.float32))  # 3 arrays (H, W)
    excess = red - green
    a, b, c, d = config.COLOR_RED_EXCESS
    r0, r1 = config.COLOR_RED_FADE
    g0, g1 = config.COLOR_GREEN_FADE
    # Suppress neutral pixels, saturated signage and brightly lit wood.
    support = np.clip((excess - a) / (b - a), 0, 1)
    support *= np.clip((d - excess) / (d - c), 0, 1)
    support *= np.clip((r1 - red) / (r1 - r0), 0, 1)
    support *= np.clip((g1 - green) / (g1 - g0), 0, 1)
    return cv2.filter2D(support, -1, kernel, borderType=cv2.BORDER_CONSTANT)  # (H, W)


def _disk_kernel():
    # The disk and surrounding ring each have unit mass before weighting.
    y, x = np.ogrid[-13:14, -13:14]
    distance = np.hypot(x, y)  # (27, 27)
    disk = distance <= 7
    ring = (distance > 9) & (distance <= 13)
    return (disk / disk.sum() - 0.8 * ring / ring.sum()).astype(np.float32)


_KERNEL = _disk_kernel()


def color_scores(crop, diameter):
    """Rescale the expected ball to 16 pixels and score full disks only."""
    width, height = crop.size
    if not 16 <= diameter <= min(width, height) / 2:
        raise ValueError("Use a crop at least two ball diameters across, diameter >= 16")
    w, h = round(width * 16 / diameter), round(height * 16 / diameter)
    small = cv2.resize(np.asarray(crop), (w, h), interpolation=cv2.INTER_AREA)
    scores = _response(small, _KERNEL)
    scores[:8] = scores[-8:] = scores[:, :8] = scores[:, -8:] = 0
    return scores


def load_color_ball(region, diameter=config.BALL_DIAMETER_PX,
                    threshold=config.BALL_MIN_CONFIDENCE):
    """Search one chronological stream. Only measured centres can produce boxes."""
    left, top, right, bottom = region
    width, height = right - left, bottom - top
    if min(left, top) < 0 or not 16 <= diameter <= min(width, height) / 2:
        raise ValueError("Use a nonnegative crop at least two ball diameters across, diameter >= 16")
    if not 0 <= threshold <= 1:
        raise ValueError("Ball threshold must be in [0,1]")
    previous = None

    def detect(clip_id, frame):
        nonlocal previous
        window = frame.ball_roi or region
        left, top, right, bottom = window
        if (right - left, bottom - top) != (width, height):
            raise ValueError("Color window size changed")
        if min(left, top) < 0 or right > frame.image.width or bottom > frame.image.height:
            raise ValueError("Ball search rectangle extends past the original image")
        scores = color_scores(frame.image.crop(window), diameter)
        h, w = scores.shape
        _, score, _, (u, v) = cv2.minMaxLoc(scores)
        required = max(threshold, config.COLOR_ACQUIRE_SCORE)
        if previous is not None:
            clip, time, px, py = previous
            dt = frame.timestamp_s - time
            if clip == clip_id and 0 < dt <= config.COLOR_MEMORY_S:
                # Map the previous source centre into this frame's resized window.
                px = (px - left) * w / width - 0.5
                py = (py - top) * h / height - 0.5
                # A half-diameter allowance covers localisation noise and blur.
                radius = 16 * (0.5 + config.COLOR_SPEED_DIAMETERS_S * dt)
                dy, dx = np.ogrid[:h, :w]
                nearby = ((dx - px)**2 + (dy - py)**2 <= radius**2).astype(np.uint8)
                _, local, _, point = cv2.minMaxLoc(scores, mask=nearby)
                if local > np.finfo(np.float32).eps and local >= threshold:
                    score, (u, v), required = local, point, threshold
        if score < required:
            return []

        # Sample indices denote pixel centres. Cached xyxy boxes use pixel edges.
        cx = left + (u + 0.5) * width / w
        cy = top + (v + 0.5) * height / h
        previous = clip_id, frame.timestamp_s, cx, cy
        radius = diameter / 2
        box = (cx - radius, cy - radius, cx + radius, cy + radius)
        return [Observation(clip_id, frame.frame_id, frame.timestamp_s, "basketball",
                            box, "fallback", confidence=min(1.0, score))]

    return detect
