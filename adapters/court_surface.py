"""Soft court evidence from a visible playing surface or metric calibration."""

import cv2
import numpy as np

from geometry.court_homography import project_points


def _surface(rgb):
    """Estimate connected areas of floor colour around the lower centre."""
    h, w = rgb.shape[:2]
    scale = min(1., 480 / max(h, w))
    small = cv2.resize(rgb, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    hue, sat, value = cv2.split(cv2.cvtColor(small, cv2.COLOR_RGB2HSV))
    coloured = (sat >= 40) & (value >= 75)
    seed = np.s_[int(.55*h):int(.8*h), w//5:4*w//5]
    counts = np.bincount(hue[seed][coloured[seed]], minlength=180)
    # Smooth a circular histogram to avoid splitting red across 179 and 0.
    mode = np.convolve(np.pad(counts, 6, mode="wrap"), np.ones(13), mode="valid").argmax()
    delta = np.abs(hue.astype(int) - mode)
    mask = np.uint8(coloured & (np.minimum(delta, 180-delta) <= 14))
    if mask[seed].mean() < .35:
        return None
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    kernel = np.ones((max(3, h//24 | 1), max(3, w//14 | 1)), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if len(stats) < 2:
        return None
    # A foreground body can split the floor in two. Keep substantial parts
    # of the same colour that reach the lower band on either side.
    keep = stats[:, cv2.CC_STAT_AREA] > .025*h*w
    keep[0] = False
    keep &= np.bincount(labels[int(.55*h):int(.8*h)].ravel(), minlength=len(stats)) > .008*h*w
    floor = np.uint8(keep[labels])
    if not .10 <= floor.mean() <= .80 or floor[seed].mean() < .35:
        return None
    # Players occlude the paint. Fill enclosed holes but retain the outer contour.
    contours, _ = cv2.findContours(floor, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(floor, contours, -1, 1, cv2.FILLED)


def floor_support(rgb, boxes):
    """Native uint8 RGB (H,W,3) and N xyxy boxes to N scores or missing values.

    The painted area is a proxy for play, not a calibrated boundary. An
    uncoloured surface or an ambiguous view gives no evidence.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB image")
    h, w = rgb.shape[:2]
    if not len(boxes) or min(h, w) < 32 or max(h, w) > 15*min(h, w):
        return [None]*len(boxes)
    mask = _surface(rgb)
    if mask is None:
        return [None]*len(boxes)
    sy, sx = mask.shape[0]/h, mask.shape[1]/w
    signed = cv2.distanceTransform(mask, cv2.DIST_L2, 3) - cv2.distanceTransform(1-mask, cv2.DIST_L2, 3)
    scores = []
    for left, top, right, bottom in boxes:
        x, y = int(.5*(left+right)*sx), int(bottom*sy)
        if not (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0]):
            scores.append(None)
            continue
        margin = max(3., .14*(bottom-top)*sy)
        scores.append(float(np.clip(.5 + signed[y, x]/(2*margin), 0, 1)))
    return scores


def court_support(H, bounds, boxes):
    """Image-to-metres homography and (length,width) for this camera pose.

    The centre of the bottom edge approximates a ground contact point.
    Support increases linearly from 0 a metre outside to 1 a metre inside.
    """
    if H is None:
        return [None]*len(boxes)
    limits = np.asarray(bounds, dtype=float)
    if limits.shape != (2,) or not np.isfinite(limits).all() or min(limits) <= 0:
        raise ValueError("Expected positive finite court dimensions")
    scores = []
    for left, _, right, bottom in boxes:
        try:
            point = project_points([[(left+right)/2, bottom]], H)[0]
        except ValueError:
            scores.append(None)
            continue
        edge = np.minimum(point, limits-point).min()
        scores.append(float(np.clip(.5 + edge/2, 0, 1)))
    return scores
