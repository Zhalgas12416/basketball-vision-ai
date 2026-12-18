"""Learn two kit colours from isolated, sharp torso crops on the preview grid."""

import numpy as np
from PIL import Image

from adapters.base_tracker import decode_mask
from configs import config


def torso_feature(image, player, image_size):
    """Return a circular HSV feature or None when there is too little evidence."""
    x, y, r, b = player.bbox_xyxy
    sx, sy = image.width / image_size[0], image.height / image_size[1]
    l, t, u, v = config.TORSO_FRACTIONS
    box = (round((x + l*(r-x))*sx), round((y + t*(b-y))*sy),
           round((x + u*(r-x))*sx), round((y + v*(b-y))*sy))
    crop = image.crop(box)
    if min(crop.size) < 5:
        return None
    use = np.ones((crop.height, crop.width), dtype=bool)
    if player.mask_rle is not None:
        mask = Image.fromarray(decode_mask(player.mask_rle))  # (original H, W)
        if list(mask.size) != list(image_size):
            raise ValueError("Mask and source dimensions differ")
        use = np.asarray(mask.resize(image.size, Image.Resampling.NEAREST).crop(box))
    if use.sum() < max(24, use.size / 3):
        return None
    gray = np.asarray(crop.convert("L"), dtype=float)  # (H, W)
    lap = (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2]
           + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1])  # (H-2, W-2)
    valid = (use[1:-1, 1:-1] & use[:-2, 1:-1] & use[2:, 1:-1]
             & use[1:-1, :-2] & use[1:-1, 2:])
    if valid.sum() < 8 or lap[valid].var() < config.TEAM_MIN_BLUR_VARIANCE:
        return None
    # PIL RGB -> HSV. Saturation suppresses unstable hue on white jerseys.
    h, s, value = np.asarray(crop.convert("HSV"))[use].T / 255.0  # 3 x (N,)
    angle = h * 2 * np.pi
    pixels = np.column_stack((s*np.cos(angle), s*np.sin(angle), value))  # (N, 3)
    return np.median(pixels, axis=0)  # (3,)


def clean_torsos(image, players, image_size, indices):
    """Sample selected rows while accounting for occlusion by all players."""
    if not players:
        return
    boxes = np.asarray([p.bbox_xyxy for p in players])  # (P, 4)
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    for i in indices:
        lo = np.maximum(boxes[:, :2], boxes[i, :2])
        hi = np.minimum(boxes[:, 2:], boxes[i, 2:])
        overlap = np.maximum(0, hi - lo).prod(axis=1)
        iou = overlap / (areas + areas[i] - overlap)  # (P,)
        iou[i] = 0
        if iou.max() > config.TEAM_MAX_IOU:
            continue
        feature = torso_feature(image, players[i], image_size)
        if feature is not None:
            yield i, feature


def sample_teams(image, players, image_size, excluded, samples):
    indices = [i for i, p in enumerate(players)
               if p.temp_track_id is not None and p.temp_track_id not in excluded]
    for i, feature in clean_torsos(image, players, image_size, indices):
        samples[players[i].temp_track_id].append(feature)


def cluster_teams(samples):
    """One median per track gives long and short tracks equal fitting weight."""
    result = {key: {"team": None, "samples": len(values), "agreement": None}
              for key, values in samples.items()}
    keys = sorted(k for k, v in samples.items() if len(v) >= config.TEAM_MIN_SAMPLES)
    if len(keys) < 2:
        return result
    points = np.stack([np.median(samples[k], axis=0) for k in keys])  # (T, 3)
    # Deterministic farthest-point initialization, then Lloyd's k=2 updates.
    first = np.linalg.norm(points - points.mean(axis=0), axis=1).argmax()
    second = np.linalg.norm(points - points[first], axis=1).argmax()
    centers = points[[first, second]]
    for _ in range(50):
        if np.linalg.norm(centers[1] - centers[0]) < config.TEAM_MIN_SEPARATION:
            return result
        distances = np.linalg.norm(points[:, None] - centers, axis=2)  # (T, 2)
        labels = distances.argmin(axis=1)
        if np.all(labels == labels[0]):
            return result
        updated = np.stack([points[labels == i].mean(axis=0) for i in range(2)])
        if np.allclose(updated, centers):
            break
        centers = updated
    else:
        return result
    centers = centers[np.argsort(centers[:, 2])]  # A has lower average brightness
    for key in keys:
        dist = np.linalg.norm(np.asarray(samples[key])[:, None] - centers, axis=2)
        votes = np.bincount(dist.argmin(axis=1), minlength=2)
        agreement = float(votes.max() / votes.sum())
        result[key]["agreement"] = agreement
        if agreement >= config.TEAM_MIN_AGREEMENT:
            result[key]["team"] = "AB"[votes.argmax()]
    return result
