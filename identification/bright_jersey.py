"""Read an isolated bright zero from a grayscale player crop."""

import cv2
import numpy as np


def read_bright_zero(gray):
    """Find a centered, isolated bright zero that persists across thresholds."""
    height, width = gray.shape
    if height < 14 or width < 6:
        return None
    votes = []
    for threshold in (120, 150, 180, 200):
        mask = np.uint8(gray >= threshold)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        eligible = [(x, y, w, h) for x, y, w, h, area in stats[1:]
                    if .18*width <= x + w/2 <= .82*width and .23*height <= y + h/2 <= .44*height
                    and max(14, .055*height) <= h <= .18*height and .18 <= w/h <= .85
                    and area/(w*h) >= .14]
        for x, y, w, h in eligible:
            if w < 6 or w/h < .25 or min(x, width-x-w) < .35*h:
                continue
            if any((left, top, other_w, other_h) != (x, y, w, h)
                   and abs(top + other_h/2 - y - h/2) <= .25*h and min(other_h, h)/max(other_h, h) >= .65
                   and abs(left + other_w/2 - x - w/2) <= 1.25*h for left, top, other_w, other_h in eligible):
                continue
            patch = mask[y:y+h, x:x+w]
            _, _, holes, _ = cv2.connectedComponentsWithStats(np.pad(1-patch, 1, constant_values=1), connectivity=4)
            # Padding connects exterior pixels, leaving enclosed holes after the background and exterior labels.
            interior = [(left-1, top-1, hole_w, hole_h, area)
                        for left, top, hole_w, hole_h, area in holes[2:] if area >= 4]
            if len(interior) != 1:
                continue
            left, top, hole_w, hole_h, area = interior[0]
            symmetry = min(np.mean(patch == patch[:, ::-1]), np.mean(patch == patch[::-1]))
            if (.35 <= (left + hole_w/2)/w <= .65 and .36 <= (top + hole_h/2)/h <= .64
                    and hole_h/h >= .58 and .1 <= area/(w*h) <= .55 and symmetry >= .80):
                votes.append((threshold, int(x), int(y), int(w), int(h), float(symmetry)))
    for threshold, x, y, w, h, score in votes:
        if any(level != threshold and abs(left + other_w/2 - x - w/2) <= 2
               and abs(top + other_h/2 - y - h/2) <= 2 for level, left, top, other_w, other_h, _ in votes):
            return [threshold, x, y, w, h, score]
    return None
