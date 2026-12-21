"""Join E-BARD crop labels to native player boxes by image content."""

from collections import Counter
from io import BytesIO
import json

import numpy as np
from PIL import Image


PATCH_SIZE = (24, 32)
MAX_ERROR = .06
MIN_GAP = .04
MAX_SIDE_DIFFERENCE = 3


def thumbnail(image):
    return np.asarray(image.convert("RGB").resize(PATCH_SIZE, Image.Resampling.BILINEAR),
                      dtype=np.float32) / 255.


def crop_matches(image, boxes, labeled_crops):
    """Return unambiguous one-to-one crop/box matches and exclusion counts.

    Box keys are original reference indices. A labeled crop is (name, image).
    The join uses RGB and dimensions only. Team and role predictions are absent.
    """
    if not boxes or not labeled_crops:
        return {}, Counter(crop_without_match=len(labeled_crops))
    keys, patches, sizes = [], [], []
    for index, box in boxes.items():
        x, y, right, bottom = map(round, box)
        if x >= right or y >= bottom:
            continue
        patch = image.crop((x, y, right, bottom))
        keys.append(index)
        patches.append(thumbnail(patch))
        sizes.append(patch.size)
    if not patches:
        return {}, Counter(crop_without_match=len(labeled_crops))
    rgb = np.asarray(patches)
    sizes = np.asarray(sizes)
    proposed = {}
    counts = Counter()
    for name, crop in labeled_crops:
        error = np.abs(rgb - thumbnail(crop)).mean(axis=(1, 2, 3))
        eligible = np.flatnonzero((np.abs(sizes - crop.size) <= MAX_SIDE_DIFFERENCE).all(axis=1))
        if not len(eligible):
            counts["no_size_match"] += 1
            continue
        ranked = sorted(eligible, key=lambda i: error[i])
        best = ranked[0]
        if error[best] > MAX_ERROR:
            counts["high_error"] += 1
            continue
        if len(ranked) > 1 and error[ranked[1]] - error[best] < MIN_GAP:
            counts["ambiguous"] += 1
            continue
        proposed.setdefault(keys[best], []).append((name, float(error[best])))
    matched = {}
    for key, candidates in proposed.items():
        if len(candidates) == 1:
            matched[key] = candidates[0]
        else:
            counts["duplicate_box_candidates"] += len(candidates)
    return matched, counts


def frame_labels(archive, games, labels, game, frame, image, truth):
    colors = json.loads(archive.read(f"colors/{game}_color.json"))
    if set(colors) != {"1", "2"} or len(set(colors.values())) != 2:
        raise ValueError(f"Expected two reference colors for {game}")
    team = {colors["1"]: "A", colors["2"]: "B"}
    crops = []
    counts = Counter()
    for name in games[game].get(frame, []):
        if labels[name] not in team:
            counts["nonteam_color"] += 1
            continue
        with Image.open(BytesIO(archive.read(name))) as source:
            crops.append((name, source.convert("RGB")))
    boxes = {i: box for i, (role, box) in enumerate(truth) if role == "player"}
    matches, excluded = crop_matches(image, boxes, crops)
    counts.update(excluded)
    counts["labeled_crops"] = len(crops)
    counts["joined_players"] = len(matches)
    return {i: dict(team=team[labels[name]], crop=name, pixel_error=error)
            for i, (name, error) in matches.items()}, counts
