"""YOLOX person proposals from the full frame and overlapping native-image crops."""

import numpy as np

from adapters.player_proposals import infer, suppress
from adapters.player_recovery import iou
from configs import config


MODES = ("full", "halves", "tiles", "supported")
MIN_TILE_IOU = .35
MIN_UNSUPPORTED_SCORE = .75


def _regions(w, h, count):
    # Two overlapping strips or three smaller windows along the long axis.
    length, width = max(w, h), min(w, h)
    span = round(length * (.60 if count == 2 else .45))
    depth = width if count == 2 else min(span, width)
    top = (width - depth) // 2
    for start in np.linspace(0, length-span, count):
        x = round(start)
        if w >= h:
            yield x, top, x+span, top+depth
        else:
            yield top, x, top+depth, x+span


def _view(net, rgb, region):
    h, w = rgb.shape[:2]
    l, t, r, b = region
    raw = infer(net, rgb, region)
    boxes = suppress(raw[raw[:, 4] >= config.PERSON_LOW_SCORE])
    # Discard cut bodies near internal seams. Preserve real frame edges.
    margin = max(1, round(min(r-l, b-t) * .01))
    return [p for p in boxes if (l == 0 or p[0] > l+margin)
            and (t == 0 or p[1] > t+margin) and (r == w or p[2] < r-margin)
            and (b == h or p[3] < b-margin)]


def proposals(net, rgb, *, modes=MODES, full_boxes=None):
    """Run each requested view once. Return native xyxy and score lists per mode."""
    if not modes or not set(modes).issubset(MODES):
        raise ValueError(f"Expected modes from {MODES}")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 2 or rgb.dtype != np.uint8:
        raise ValueError("Expected an H x W x 3 uint8 RGB frame")
    h, w = rgb.shape[:2]
    full = _view(net, rgb, (0, 0, w, h)) if full_boxes is None else full_boxes
    result = {"full": full} if "full" in modes else {}
    for count, names in ((2, ("halves",)), (3, ("tiles", "supported"))):
        requested = [mode for mode in names if mode in modes]
        if not requested:
            continue
        extra = [p for region in _regions(w, h, count) for p in _view(net, rgb, region)]
        for mode in requested:
            candidates = extra
            if mode == "supported":
                candidates = [p for p in extra if p[4] >= MIN_UNSUPPORTED_SCORE
                              or any(iou(p, q) >= MIN_TILE_IOU for q in full)]
            result[mode] = suppress(np.asarray(full + candidates))
    return result


def detect(net, rgb, *, mode="supported"):
    """Return N rows [x1, y1, x2, y2, score], including weak continuations."""
    return proposals(net, rgb, modes=(mode,))[mode]

def height_filter(boxes, image_height, limits):
    """Optional camera-specific player height range, relative to frame height."""
    low, high = limits
    if not 0 <= low < high <= 1:
        raise ValueError("Expected 0 <= minimum height < maximum height <= 1")
    return [b for b in boxes if low*image_height <= b[3]-b[1] <= high*image_height]
