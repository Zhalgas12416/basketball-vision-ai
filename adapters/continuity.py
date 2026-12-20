"""Optional online recovery of fragmented YOLOX identities after brief gaps."""

from dataclasses import dataclass, replace

import numpy as np

from adapters.association import associate_players as baseline
from adapters.player_motion import KalmanBox, assignment
from configs import config


@dataclass
class _History:
    identity: str
    motion: KalmanBox
    last: float
    hits: int


def _translation(before, after):
    """Estimate a common image shift from similar-sized boxes, in pixels."""
    zero = np.zeros(2)
    if min(len(before), len(after)) < 3:
        return zero
    a, b = np.asarray(before), np.asarray(after)
    size_a = a[:, 2:] - a[:, :2]
    size_b = b[:, 2:] - b[:, :2]
    delta = (b[:, :2]+size_b/2)[None] - (a[:, :2]+size_a/2)[:, None]  # (N,M,2)
    scale = float(np.median(size_a[:, 1]))
    ratio = size_b[None] / size_a[:, None]
    valid = ((ratio > .67) & (ratio < 1.5)).all(axis=2)
    valid &= np.linalg.norm(delta, axis=2) < 2*scale
    offsets = delta[valid]
    if len(offsets) < 3:
        return zero
    bins, counts = np.unique(np.rint(offsets/(.2*scale)), axis=0, return_counts=True)
    shift = bins[counts.argmax()] * (.2*scale)
    if np.linalg.norm(shift) < .3*scale:
        return zero
    residual = np.linalg.norm(delta-shift, axis=2)/scale
    pairs = assignment(np.where(valid, residual, np.inf), .2)
    if len(pairs) < max(3, .5*max(len(a), len(b))):
        return zero
    return np.median([delta[i, j] for i, j in pairs], axis=0)


def associate_players(frames_with_rows, *, retention_s=.8, compensate=False, **options):
    """Preserve measured boxes. Rejoin unambiguous starts to missing detector IDs."""
    if not np.isfinite(retention_s) or retention_s < 0:
        raise ValueError("retention_s must be finite and nonnegative")
    previous, histories = [], {}
    lifetime = max(retention_s, options.get("max_gap_s", config.PLAYER_MAX_GAP_S))
    # A base ID may return after we transferred its public identity to a new ID.
    # Reserve the new ID as a spare for that return.
    spare = {}
    protected = set()

    def inputs():
        for frame, observations in frames_with_rows:
            raw = list(observations)
            protected.update(r.temp_track_id for r in raw if r.temp_track_id is not None)
            yield frame, raw

    shift = np.zeros(2)
    stats = options.get("metrics")
    if stats is not None:
        stats.update(rejoins=0, pan_frames=0)
    for frame, rows in baseline(inputs(), **options):
        now = frame.timestamp_s
        people = {r.temp_track_id: i for i, r in enumerate(rows)
                  if r.label == "player" and r.source == "yolox" and r.temp_track_id not in protected}
        current = [rows[i].bbox_xyxy for i in people.values()
                   if (rows[i].confidence or 0.) >= config.PERSON_MIN_SCORE]
        if compensate:
            translation = _translation(previous, current)
            shift += translation
            if stats is not None:
                stats["pan_frames"] += int(translation.any())
        previous = current
        boxes = {k: np.asarray(rows[i].bbox_xyxy)-np.tile(shift, 2) for k, i in people.items()}
        histories = {k: h for k, h in histories.items() if now-h.last <= lifetime+1e-9}
        for h in histories.values():
            h.motion.predict(now)
        missing = [k for k, h in histories.items() if k not in people and h.hits >= 2
                   and now-h.last <= retention_s+1e-9 and h.identity not in protected]
        starts = [k for k in people if k not in histories and k not in spare]
        if missing and starts:
            cost = np.full((len(missing), len(starts)), np.inf)
            for i, key in enumerate(missing):
                h = histories[key]
                for j, new in enumerate(starts):
                    box = boxes[new]
                    size = box[2:] - box[:2]
                    ratio = size / h.motion.x[2:]
                    delta = np.linalg.norm(box[:2] + size/2 - h.motion.x[:2]) / size[1]
                    if (np.all((ratio > .65) & (ratio < 1.55)) and
                            delta < .35 and h.motion.mahalanobis(box) < 12):
                        cost[i,j] = delta + .3*np.abs(np.log(ratio)).sum()
            for i, j in assignment(cost, .45):
                alternatives = np.r_[np.delete(cost[i], j), np.delete(cost[:, j], i)]
                if np.any(alternatives < cost[i,j] + .12):
                    continue
                histories[starts[j]] = histories.pop(missing[i])
                spare[missing[i]] = starts[j]
                if stats is not None:
                    stats["rejoins"] += 1
        for k, i in people.items():
            if k not in histories:
                histories[k] = _History(spare.pop(k, k), KalmanBox(boxes[k], now), now, 1)
            else:
                h = histories[k]
                h.motion.update(boxes[k])
                h.last = now
                h.hits += 1
            rows[i] = replace(rows[i], temp_track_id=histories[k].identity)
        yield frame, rows
