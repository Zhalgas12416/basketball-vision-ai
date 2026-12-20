"""Read green print on light uniforms using synthetic glyphs."""

from functools import lru_cache

import cv2
import numpy as np

from identification.recovery_jersey import _candidate, _library


_templates = lru_cache(maxsize=1)(_library)
_UNKNOWN = (None, 0., 0.)


def read_light(crop, minimum=.84, margin=.06, single_minimum=.90, single_margin=.10,
               shorts_minimum=.87, shorts_margin=.05):
    """Return digits, correlation and runner-up gap for a native H x W x 3 BGR box."""
    height, width = crop.shape[:2]
    if height < 88 or width < 20:
        return _UNKNOWN
    b, g, r = cv2.split(crop.astype(np.float32))
    darkness = 215 - (b + g + r) / 3
    green = g - r
    torso = np.s_[int(.14 * height):int(.35 * height), width // 5:4 * width // 5]
    candidates = []
    # Luma separates glyph edges. Green excess suppresses skin and shadows.
    if np.mean(darkness[torso] < 65) >= .20 and np.mean(green[torso] > 20) >= .02:
        upper = slice(0, int(.42 * height))
        for weight in (2., 3.):
            ink = np.clip(darkness[upper] + weight * green[upper], 0, 255).astype(np.uint8)
            for level in range(64, 181, 6):
                vote = _candidate(ink, height, level, _templates())
                if vote is None:
                    continue
                score, gap, digits = vote
                # A cropped pair can leave one convincing stroke.
                if len(digits) == 1 and (score < single_minimum or gap < single_margin):
                    continue
                if score >= minimum and gap >= margin:
                    candidates.append(vote)

    # Shorts have smaller print. Require a complete pair on light fabric.
    panel = np.s_[int(.56 * height):int(.67 * height), width // 5:4 * width // 5]
    if np.mean(darkness[panel] < 85) >= .35 and np.mean(green[panel] > 10) >= .02:
        lower = slice(int(.51 * height), int(.77 * height))
        for weight in (0., 1.):
            ink = np.clip(darkness[lower] + weight * green[lower], 0, 255).astype(np.uint8)
            for level in range(82, 135, 4):
                vote = _candidate(ink, .6 * height, level, _templates())
                if vote and len(vote[2]) == 2 and vote[0] >= shorts_minimum and vote[1] >= shorts_margin:
                    candidates.append(vote)
    if len({v[2] for v in candidates}) != 1:
        return _UNKNOWN
    score, gap, digits = max(candidates)
    return digits, score, gap
