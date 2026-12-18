"""Frame-level, one-to-one association for person detections in one clip."""

from dataclasses import dataclass, replace
from math import exp, isfinite
from numbers import Real

import numpy as np

from configs import config
from identification.teams import clean_torsos


def _assign(cost, miss):
    """Rectangular Hungarian assignment. Each row can pay 'miss' to stay unmatched."""
    n, m = cost.shape  # tracks, detections
    if not n or not m:
        return {}
    # Each track has an independent exit. Impossible edges cannot consume a detection.
    matrix = np.full((n, m+n), miss, dtype=float)
    matrix[:, :m] = np.where(cost < miss, cost, np.inf)
    # Column 0 is the root of the current augmenting path. Indices are 1-based.
    owner = np.zeros(m+n+1, dtype=int)
    parent = np.zeros_like(owner)
    u, v = np.zeros(n+1), np.zeros(m+n+1)
    for i in range(1, n+1):
        owner[0] = i
        j = 0
        used = np.zeros_like(owner, dtype=bool)
        slack = np.full(m+n+1, np.inf)
        while owner[j]:
            used[j] = True
            row = owner[j]
            free = np.flatnonzero(~used)
            reduced = matrix[row-1, free-1] - u[row] - v[free]
            better = reduced < slack[free]
            slack[free[better]] = reduced[better]
            parent[free[better]] = j
            j = free[np.argmin(slack[free])]
            delta = slack[j]
            u[owner[used]] += delta
            v[used] -= delta
            slack[free] -= delta
        # Flip the path back to the new track, reassigning earlier choices if cheaper.
        while j:
            owner[j] = owner[parent[j]]
            j = parent[j]
    return {j: int(i-1) for j, i in enumerate(owner[1:m+1]) if i}


@dataclass
class _Track:
    box: np.ndarray         # (4,) filtered xyxy for matching only, original pixels
    observed: np.ndarray    # (4,) last actual measurement for the velocity update
    time: float
    velocity: np.ndarray    # (2,) pixels/second
    strong_time: float
    sam_id: str | None
    kit: tuple[np.ndarray, ...]  # up to PLAYER_KIT_HISTORY observed (3,) colour vectors


def _appearance(frame, rows, indices, source_size):
    """Compare jerseys in the original box coordinates, including scaled previews."""
    people = [i for i, row in enumerate(rows) if row.label == "player"]
    selected = set(indices)
    sample = [j for j, i in enumerate(people) if i in selected]
    players = [rows[i] for i in people]
    features = {}
    for j, feature in clean_torsos(frame.image, players, source_size or frame.image.size, sample):
        # Downweight noisy hue on very dark pixels using chroma S*V.
        x, y, v = feature
        features[people[j]] = np.array([v*x, v*y, v])  # (3,)
    return features


def _matches(active, rows, indices, now, features, stats, weak=False):
    if not active or not indices:
        return {}
    keys = list(active)
    boxes = np.array([rows[i].bbox_xyxy for i in indices])  # (N, 4)
    sizes = boxes[:, 2:] - boxes[:, :2]                     # (N, 2)
    centers = boxes[:, :2] + sizes / 2
    cost = np.full((len(keys), len(indices)), np.inf)
    for k, key in enumerate(keys):
        track = active[key]
        dt = now - track.time
        last = track.box
        size = last[2:] - last[:2]
        delta = centers - (last[:2] + size / 2)
        shift = track.velocity * dt
        predicted = last.reshape(2, 2) + shift              # (2, 2)
        lo = np.maximum(boxes[:, :2], predicted[0])
        hi = np.minimum(boxes[:, 2:], predicted[1])
        overlap = np.maximum(hi - lo, 0).prod(axis=1)
        iou = overlap / (size.prod() + sizes.prod(axis=1) - overlap)
        distance = np.linalg.norm(delta - shift, axis=1) / size[1]
        travel = np.linalg.norm(delta, axis=1) / size[1]
        similar = ((sizes >= size / 2) & (sizes <= size * 2)).all(axis=1)
        valid = similar & (distance <= 0.55 + dt) & (travel <= 0.45 + 4 * dt)
        if weak:
            valid &= (iou >= config.PLAYER_WEAK_IOU) & (dt <= config.PLAYER_WEAK_MAX_GAP_S)
        scale = np.abs(np.log(sizes[:, 1] / size[1]))
        values = 1 - iou + distance + 0.5 * scale + 0.5 * dt
        # SAM identifiers include the chunk's first frame. Only trust a plausible pair.
        if track.sam_id:
            for j, index in enumerate(indices):
                if rows[index].temp_track_id == track.sam_id:
                    values[j] = 0
        if features and len(track.kit) >= config.PLAYER_KIT_MIN_SAMPLES:
            reference = np.median(track.kit, axis=0)  # (3,) from earlier strong boxes only
            for j in np.flatnonzero(valid):
                feature = features.get(indices[j])
                if feature is None:
                    continue
                difference = np.linalg.norm(feature - reference)
                fraction = (difference - config.PLAYER_KIT_NOISE) / (
                    config.PLAYER_KIT_CONFLICT - config.PLAYER_KIT_NOISE)
                penalty = config.PLAYER_KIT_PENALTY * min(1., max(0., fraction))
                stats["comparisons"] += 1
                if values[j] < config.PLAYER_MISS_COST <= values[j] + penalty:
                    stats["rejected_pairs"] += 1
                values[j] += penalty
        cost[k, valid] = values[valid]
    return {indices[j]: keys[k] for j, k in _assign(cost, config.PLAYER_MISS_COST).items()}


def associate_players(frames_with_rows, *, max_gap_s=config.PLAYER_MAX_GAP_S,
                      person_score=0.0, link_sam=False, metrics=None, appearance=False,
                      source_size=None, kit_min_score=0.0):
    """Match strong boxes first, then let weak YOLOX boxes continue unmatched tracks.

    No output is synthesized for a missed player. Existing IDs are left untouched
    except for SAM player IDs when cross-chunk association is explicitly enabled.
    For sparse replays, source_size is the original (width, height). kit_min_score
    prevents previously accepted weak boxes from teaching the jersey model.
    """
    if (isinstance(max_gap_s, bool) or not isinstance(max_gap_s, Real)
            or not isfinite(max_gap_s) or max_gap_s < 0):
        raise ValueError("max_gap_s must be finite and nonnegative")
    if not 0 <= person_score <= 1:
        raise ValueError("person_score must be in [0,1]")
    if not 0 <= kit_min_score <= 1:
        raise ValueError("kit_min_score must be in [0,1]")
    active = {}
    reserved = set()
    next_id = 1
    previous = -1
    clip_id = None
    stats = dict(image_frames=0, clean_torsos=0, comparisons=0, rejected_pairs=0)
    if metrics is not None:
        metrics.update(new_tracks=0, weak_matches=0, weak_discarded=0)
        if appearance:
            metrics["appearance"] = stats
    for frame, detections in frames_with_rows:
        now = frame.timestamp_s
        if not isfinite(now) or now < 0 or now <= previous:
            raise ValueError("Frame timestamps must be finite, nonnegative and increasing")
        previous = now
        rows = list(detections)
        strong, weak = [], []
        drop = set()
        for i, row in enumerate(rows):
            if clip_id is None:
                clip_id = row.clip_id
            if (row.clip_id != clip_id or row.frame_id != frame.frame_id
                    or abs(row.timestamp_s - now) > 1e-6):
                raise ValueError("Detection belongs to a different clip, frame or timestamp")
            if row.label != "player":
                continue
            if row.temp_track_id is not None and not (link_sam and row.source == "sam"):
                reserved.add(row.temp_track_id)
            elif row.source == "yolox" and (row.confidence or 0) < person_score:
                if (row.confidence or 0) >= config.PERSON_LOW_SCORE:
                    weak.append(i)
                else:
                    drop.add(i)
            else:
                strong.append(i)
        active = {k: v for k, v in active.items()
                  if now - v.strong_time <= max_gap_s + 1e-9 and k not in reserved}
        for indices in (strong, weak):
            indices.sort(key=lambda i: (rows[i].bbox_xyxy, rows[i].temp_track_id or ""))
        features = {}
        if appearance and frame.image is not None:
            features = _appearance(frame, rows, strong + weak, source_size)
            stats["image_frames"] += 1
            stats["clean_torsos"] += len(features)
        matched = _matches(active, rows, strong, now, features, stats)
        used = set(matched.values())
        remaining = {k: v for k, v in active.items() if k not in used}
        continued = _matches(remaining, rows, weak, now, features, stats, weak=True)
        matched.update(continued)
        drop.update(set(weak) - continued.keys())
        if metrics is not None:
            metrics["weak_matches"] += len(continued)
            metrics["weak_discarded"] += len(drop)
        for i in strong + list(continued):
            box = np.array(rows[i].bbox_xyxy)
            if i in matched:
                key = matched[i]
                old = active[key]
                dt = now - old.time
                measured = (box - old.observed).reshape(2, 2).mean(axis=0) / dt
                # Clip jumps from detector jitter, then smooth in seconds, not frames.
                limit = config.PLAYER_SPEED_HEIGHTS_S * (old.box[3] - old.box[1])
                measured *= limit / max(limit, np.linalg.norm(measured))
                alpha = 1 - exp(-dt / config.PLAYER_VELOCITY_TAU_S)
                velocity = old.velocity + alpha * (measured - old.velocity)
                # Predict before blending. A brief merged box should not replace
                # the entire position and height history during an occlusion.
                predicted = old.box + np.tile(old.velocity * dt, 2)
                filtered = box + exp(-dt / config.PLAYER_BOX_TAU_S) * (predicted - box)
            else:
                while f"D{next_id}" in reserved:
                    next_id += 1
                key = f"D{next_id}"
                next_id += 1
                velocity = np.zeros(2)
                filtered = box
                if metrics is not None:
                    metrics["new_tracks"] += 1
            strong_time = active[key].strong_time if i in continued else now
            sam_id = rows[i].temp_track_id if rows[i].source == "sam" else None
            kit = active[key].kit if i in matched else ()
            if (i in features and i not in continued and
                    (rows[i].source != "yolox" or (rows[i].confidence or 0) >= kit_min_score)):
                kit = (kit + (features[i],))[-config.PLAYER_KIT_HISTORY:]
            active[key] = _Track(filtered, box, now, velocity, strong_time, sam_id, kit)
            rows[i] = replace(rows[i], temp_track_id=key)
        yield frame, [r for i, r in enumerate(rows) if i not in drop]
