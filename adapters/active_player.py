"""Frame-local playing-surface and perspective evidence for tracked people."""
import math

import numpy as np

from configs import active_player as cfg
from adapters.court_surface import court_support, floor_support
from adapters.player_cues import uniform_support


def perspective_support(boxes, height):
    """Approximate upright body height as an affine function of foot row.

    Estimate the upper envelope from local neighbours. Seated people bias
    the median downward. Missing depth support yields no vote.
    """
    if len(boxes) < 5:
        return [None]*len(boxes)
    b = np.asarray(boxes, dtype=float)
    y = b[:, 3]/height
    h = (b[:, 3]-b[:, 1])/height
    valid = (y < .99) & (b[:, 1] > 0) & (h > .035)
    if valid.sum() < 5:
        return [None]*len(boxes)
    dy = y[:, None]-y
    dh = h[:, None]-h
    pairs = valid[:, None] & valid & (dy > .06)
    slopes = dh[pairs]/dy[pairs]
    if len(slopes) < 3:
        return [None]*len(boxes)
    slope = np.clip(np.median(slopes), 0., 1.5)
    offset = np.quantile((h-slope*y)[valid], .7)
    expected = slope*y+offset
    return [float(math.exp(-.5*(math.log(a/e)/.33)**2)) if e > .04 and ok else None
            for a, e, ok in zip(h, expected, valid)]


def cues(image, size, players, timestamp, motion, H=None, bounds=None):
    """Native boxes and optionally downscaled RGB image to aligned feature dicts."""
    if not players:
        motion.update(timestamp, [], [])
        return []
    boxes = [p.bbox_xyxy for p in players]
    ids = [p.temp_track_id for p in players]
    rgb = np.asarray(image)
    scaled = np.asarray(boxes)*np.tile(np.array(image.size)/size, 2)
    floor = floor_support(rgb, scaled)
    kit = uniform_support(rgb, scaled)
    moving = motion.update(timestamp, ids, boxes)
    perspective = perspective_support(boxes, size[1])
    court = court_support(H, bounds, boxes)
    result = []
    for i, (x, y, r, b) in enumerate(boxes):
        ratio = (b-y)/size[1]
        scale = math.exp(-.5*(math.log(ratio/cfg.HEIGHT_CENTER)/cfg.LOG_HEIGHT_WIDTH)**2)
        result.append(dict(floor=floor[i], uniform=kit[i], motion=moving[i],
                           perspective=perspective[i], court=court[i], scale=scale))
    return result


def decide(features):
    """Return a candidate probability and an independent conservative OCR decision."""
    logit = cfg.INTERCEPT
    for key, weight in cfg.WEIGHTS.items():
        value = features[key]
        if value is not None:
            logit += weight*(2*value-1)
    probability = 1/(1+math.exp(-logit))
    scale = features["scale"]
    perspective = features["perspective"]
    court = features["court"]
    motion = features["motion"]
    if motion is not None and motion >= cfg.MOTION_RESCUE:
        return probability, True, "relative_motion"
    if court is not None and court == 0 and scale < cfg.SCALE_RESCUE:
        return probability, False, "outside_calibrated_court"
    if scale >= cfg.SCALE_RESCUE:
        return probability, True, "plausible_height"
    if perspective is not None and perspective < .5 and scale < .5:
        return probability, False, "height_disagreement"
    if features["floor"] is None and court is None:
        return probability, True, "uncertain_surface"
    if probability < cfg.MIN_PROBABILITY:
        return probability, False, "low_activity_score"
    return probability, True, "retain"


def metric_court(model):
    """Only for caller-confirmed fixed cameras with full-court metric bounds."""
    ref = model["reference"]
    if ref["units"].strip().lower() not in {"m", "metres", "meters"}:
        raise ValueError("Static court filtering requires calibration in metres")
    bounds = ref["court_size"]
    if "region" in ref and list(ref["region"]) != [0, 0, *bounds]:
        raise ValueError("Static court filtering requires full-court calibration")
    matrix = np.asarray(model["image_to_court"], dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) < 3:
        raise ValueError("Invalid image-to-court homography")
    return matrix, bounds
