"""Extract game-independent uniform descriptors in native RGB coordinates."""
import math

import cv2
import numpy as np

from configs import config


REGIONS = ("fixed", "central", "adaptive", "shorts", "multi", "foreground", "skin", "masked")
SPACES = ("rgb", "normalized", "hsv", "lab", "dominant", "histogram", "spatial", "grayworld")


def region_box(box, region="central"):
    """Half-open integer xyxy bounds. For multi, return the enclosing rectangle."""
    x, y, r, b = map(float, box)
    w, h = r-x, b-y
    if not (w > 0 and h > 0 and np.isfinite([x, y, r, b]).all()):
        raise ValueError("Expected a finite positive xyxy box")
    if region == "central":
        fractions = (.32, .21, .68, .44)
    elif region == "adaptive":
        # Extended arms widen a detection without widening the player's chest.
        half = min(.34, .09*h/w)
        fractions = (.5-half, .20, .5+half, .46)
    elif region == "shorts":
        fractions = (.28, .51, .72, .63)
    elif region == "multi":
        fractions = (.28, .21, .72, .63)
    elif region in ("fixed", "foreground", "skin", "masked"):
        fractions = config.TORSO_FRACTIONS
    else:
        raise ValueError(f"Unknown uniform region {region}")
    l, t, u, v = fractions
    return round(x+l*w), round(y+t*h), round(x+u*w), round(y+v*h)


def _histogram(hsv):
    h, s, v = hsv.T.astype(int)
    # Hue is unreliable on low-saturation or nearly black fabric.
    bins = np.where((s < 44) | (v < 25), 12+v//64, ((h+7)//15) % 12)
    return np.bincount(bins, minlength=16) / len(hsv)


def _describe(rgb, patch, use, space):
    pixels = patch[use]  # (N, 3) RGB
    if space == "dominant":
        levels = pixels.astype(int) // 32
        index = levels @ np.array([64, 8, 1])
        pixels = pixels[index == np.bincount(index).argmax()]
    if space == "lab":
        lab = cv2.cvtColor(pixels[:, None], cv2.COLOR_RGB2LAB)[:, 0]
        return (np.median(lab, axis=0)-[0., 128., 128.]) / [255., 128., 128.]
    if space in ("hsv", "histogram", "spatial"):
        hsv = cv2.cvtColor(pixels[:, None], cv2.COLOR_RGB2HSV)[:, 0]
        if space == "histogram":
            return _histogram(hsv)
        if space == "spatial":
            upper = np.nonzero(use)[0] < len(patch)//2
            if min(upper.sum(), (~upper).sum()) < 8:
                return None
            return np.concatenate([_histogram(hsv[upper]), _histogram(hsv[~upper])])/2
        hue, saturation, value = hsv.T.astype(float)
        radians = hue*(math.pi/90)
        components = np.column_stack((saturation*np.cos(radians), saturation*np.sin(radians), value))
        return np.median(components, axis=0)/255
    if space == "normalized":
        total = pixels.sum(axis=1, keepdims=True)
        return np.median(np.where(total > 0, pixels/np.maximum(total, 1), 1/3), axis=0)
    color = np.median(pixels, axis=0)/255
    if space == "grayworld":
        # Use the scene for illuminant estimation. Balancing a shirt alone erases its hue.
        step = max(1, max(rgb.shape[:2])//64)
        mean = rgb[::step, ::step].mean(axis=(0, 1))
        gain = np.clip(mean.mean()/np.maximum(mean, 1.), .5, 2.)
        color = np.clip(color*gain, 0., 1.)
    return color


def extract(rgb, box, *, region="central", space="hsv", mask=None):
    """Map (H,W,3) uint8 RGB and optional (H,W) mask to a vector or abstain.

    Histograms have 16 bins, spatial histograms 32, all other descriptors 3.
    Multi concatenates chest and shorts, doubling the descriptor length.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB")
    if space not in SPACES:
        raise ValueError(f"Unknown colour representation {space}")
    if mask is not None and mask.shape != rgb.shape[:2]:
        raise ValueError("Mask and RGB dimensions differ")
    if region == "masked" and mask is None:
        return None
    if region == "multi":
        parts = [extract(rgb, box, region=k, space=space, mask=mask) for k in ("central", "shorts")]
        if any(p is None for p in parts):
            return None
        return np.concatenate(parts)/(2 if space in ("histogram", "spatial") else math.sqrt(2))
    x, y, r, b = region_box(box, region)
    if x < 0 or y < 0 or r > rgb.shape[1] or b > rgb.shape[0] or min(b-y, r-x) < 4:
        return None
    patch = rgb[y:b, x:r]
    use = np.ones(patch.shape[:2], bool) if mask is None else mask[y:b, x:r].astype(bool)
    if region == "skin":
        _, cr, cb = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2YCrCb))
        use &= ~((cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127))
    elif region == "foreground":
        # Colour proxy only. Estimate background at the lateral edges of the detection.
        left, _, right, _ = map(round, box)
        left, right = max(left, 0), min(right, rgb.shape[1])
        sides = np.hstack((rgb[y:b, left:x], rgb[y:b, r:right]))
        third = (r-x)//3
        center = patch[:, third:-third][use[:, third:-third]]
        if len(center) < 8 or not sides.size:
            return None
        fg = np.median(center, axis=0)
        bg = np.median(sides, axis=(0, 1))
        use &= np.linalg.norm(patch-fg, axis=2) <= np.linalg.norm(patch-bg, axis=2)+8.
    if use.sum() < max(16, use.size/3):
        return None
    return _describe(rgb, patch, use, space)


def swatch(rgb, box):
    """Central median RGB for drawing. Gray marks an unavailable sample."""
    descriptor = extract(rgb, box, space="rgb")
    if descriptor is None:
        return 128, 128, 128
    return tuple(map(int, np.rint(descriptor*255)))
