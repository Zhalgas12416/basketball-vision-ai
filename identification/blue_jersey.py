"""Read isolated blue digits on light jerseys using the existing glyph library."""

from functools import lru_cache

import cv2
import numpy as np

from identification.recovery_jersey import _library, _normalize


_templates = lru_cache(maxsize=1)(_library)


def read_single_blue_digit(crop):
    height, width = crop.shape[:2]
    if min(height, width) < 20:
        return None
    red, green, blue = cv2.split(crop.astype(np.int16))
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    ink = (blue-red >= 15) & (blue-green >= 7)
    reads = []
    for maximum in (92, 110, 128, 146):
        mask = (ink & (gray <= maximum)).astype("uint8")
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        eligible = [(x, y, w, h) for x, y, w, h, area in stats[1:]
                    if .19*height <= y+h/2 <= .48*height and .20*width <= x+w/2 <= .80*width
                    and max(6, .062*height) <= h <= .19*height and .20 <= w/h <= 1.1
                    and .14 <= area/(w*h) <= .94]
        if len(eligible) != 1:
            continue
        x, y, w, h = eligible[0]
        padding = round(h*.35)
        if min(x, width-x-w) < padding:
            continue
        adjacent = np.hstack((mask[y:y+h, x-padding:x], mask[y:y+h, x+w:x+w+padding]))
        if adjacent.mean() > .12:
            continue
        scores = (_templates() @ _normalize(mask[y:y+h, x:x+w])).reshape(10, -1).max(axis=1)
        runner, winner = scores.argsort()[-2:]
        margin = scores[winner] - scores[runner]
        if scores[winner] >= .78 and margin >= .035:
            reads.append((str(winner), float(scores[winner]), float(margin)))
    if len({result[0] for result in reads}) == 1:
        return max(reads, key=lambda result: result[1])
    return None
