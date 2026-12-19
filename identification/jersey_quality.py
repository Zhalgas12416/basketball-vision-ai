"""Native RGB torso readability before either jersey reader."""
import cv2
import numpy as np

from configs import config


def detail_map(patch):
    gray = np.asarray(patch.convert("L"), np.float32)  # (H, W)
    sigma = max(gray.shape[0] / 24, 1)
    return np.abs(gray - cv2.GaussianBlur(gray, (0, 0), sigma))


def central(array):
    h, w = array.shape
    return array[h//6:h-h//6, w//4:w-w//4]


def assess(patch):
    """Mean absolute high-frequency residual, in 8-bit intensity units."""
    score = float(central(detail_map(patch)).mean())
    return score, "low_detail" if score < config.JERSEY_MIN_DETAIL else "accepted"
