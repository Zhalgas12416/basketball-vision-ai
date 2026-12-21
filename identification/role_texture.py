"""Experimental CIELAB torso texture and shirt/shorts color features."""

import cv2
import numpy as np

from identification.uniform_features import region_box


TEXTURE_FEATURE_NAMES = (
    "shirt_lab_chroma", "shirt_achromatic_fraction", "shirt_lab_lightness",
    "shirt_lightness_std", "sobel_x", "sobel_y", "sobel_x_fraction",
    "stripe_2_to_3", "stripe_4_to_6", "stripe_7_to_10",
    "stripe_vertical_coherence", "shorts_lab_chroma",
    "shorts_achromatic_fraction", "shorts_lab_lightness",
    "shirt_minus_shorts_lightness", "shirt_unavailable", "shorts_unavailable",
)


def _lab_patch(rgb, box, region):
    x, y, right, bottom = region_box(box, region)
    height, width = rgb.shape[:2]
    x, y = max(0, x), max(0, y)
    right, bottom = min(width, right), min(height, bottom)
    if right - x < 8 or bottom - y < 6:
        return None
    resized = cv2.resize(rgb[y:bottom, x:right], (32, 24), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_RGB2LAB).astype(np.float64)


def _color(lab):
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    return [chroma.mean() / 128, (chroma < 12).mean(), lab[..., 0].mean() / 255]


def texture_features(rgb, box):
    """Native RGB image and xyxy detector box yield the ordered finite texture vector."""
    shirt = _lab_patch(rgb, box, "adaptive")
    shorts = _lab_patch(rgb, box, "shorts")
    shirt_color = [0., 0., 0.] if shirt is None else _color(shirt)
    shorts_color = [0., 0., 0.] if shorts is None else _color(shorts)
    texture = [0.] * 8
    if shirt is not None:
        gray = shirt[..., 0] / 255
        gx = np.abs(cv2.Sobel(gray, cv2.CV_64F, 1, 0)).mean() / 4
        gy = np.abs(cv2.Sobel(gray, cv2.CV_64F, 0, 1)).mean() / 4
        centered = gray - gray.mean(axis=1, keepdims=True)
        fft = np.fft.rfft(centered * np.hanning(gray.shape[1]), axis=1)
        power = np.abs(fft.mean(axis=0)) ** 2
        total = power[2:].sum() + 1e-8
        stripe_power = power[2:11].sum()
        row_power = (np.abs(fft[:, 2:11]) ** 2).sum(axis=1).mean() + 1e-8
        texture = [gray.std(), gx, gy, gx / (gx + gy + 1e-8),
                   power[2:4].sum() / total, power[4:7].sum() / total,
                   power[7:11].sum() / total, stripe_power / row_power]
    difference = shirt_color[2] - shorts_color[2] if shirt is not None and shorts is not None else 0.
    return np.asarray([*shirt_color, *texture, *shorts_color,
                       difference, shirt is None, shorts is None], dtype=float)
