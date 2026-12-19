"""Offline, clip-local identity links. All motion is in original image pixels."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from configs import config
from identification.jersey_ocr import vote


def center(row):
    return np.asarray(row.bbox_xyxy).reshape(2, 2).mean(axis=0)  # (2,) u,v


def height(row):
    return row.bbox_xyxy[3] - row.bbox_xyxy[1]


def continuous(a, b, max_gap):
    dt = b.timestamp_s - a.timestamp_s
    travel = np.linalg.norm(center(b) - center(a)) / min(height(a), height(b))
    return (0 < dt <= max_gap and
            travel <= config.SEGMENT_JITTER + config.STITCH_SPEED * dt)


def split_track(rows, cadence=0.):
    """Split large jumps. Leave a brief outlier unlabelled if the player returns."""
    max_gap = max(config.SEGMENT_MAX_GAP_S, min(1.5*cadence, config.PLAYER_MAX_GAP_S))
    current = []
    for i, row in enumerate(rows):
        if current and not continuous(current[-1], row, max_gap):
            returned = False
            last = current[-1]
            for j in range(i+1, len(rows)):
                if rows[j].timestamp_s - last.timestamp_s > max_gap:
                    break
                # A jump followed by a stationary wrong player is not a return.
                if np.linalg.norm(center(rows[j])-center(last)) <= config.SEGMENT_JITTER*height(last):
                    returned = True
                    break
            if returned:
                continue
            yield current
            current = []
        current.append(row)
    if current:
        yield current


@dataclass
class Segment:
    rows: list
    team: str
    number: str
    first_read: int
    last_read: int


def segment(rows, team, readings, *, minimum=None):
    """Each independent fragment must win its own vote."""
    if team not in ("A", "B"):
        return None
    votes = {r.frame_id: readings[r.frame_id] for r in rows if r.frame_id in readings}
    winner = vote(votes, minimum=minimum)
    if winner is None:
        return None
    support = [i for i, digits in votes.items() if digits == winner]
    return Segment(rows, team, winner, min(support), max(support))


def plausible(left, right):
    """Gate a proposed join by elapsed time, size, travel and extrapolation error."""
    a, b = left[-1], right[0]
    dt = b.timestamp_s - a.timestamp_s
    if not 0 < dt <= config.STITCH_MAX_GAP_S or not .5 <= height(a)/height(b) <= 2:
        return False
    scale = min(height(a), height(b))
    delta = (center(b) - center(a)) / scale
    limit = config.SEGMENT_JITTER + config.STITCH_SPEED * dt
    if np.linalg.norm(delta) > limit:
        return False
    # Estimate velocity over a short baseline to damp single-frame box jitter.
    earlier = next((r for r in reversed(left) if a.timestamp_s-r.timestamp_s >= .12), None)
    if earlier is None:
        return True
    velocity = (center(a) - center(earlier)) / (scale * (a.timestamp_s-earlier.timestamp_s))
    prediction = velocity * min(dt, .25)
    return np.linalg.norm(delta - prediction) <= limit


def trim_tail(a, b):
    """Find a short, unsupported trailing ID switch at a detection gap."""
    left, right = a.rows, b.rows
    stop = right[0].frame_id
    if (a.last_read >= stop or left[-1].frame_id >= b.first_read or
            left[-1].timestamp_s - right[0].timestamp_s > config.STITCH_MAX_TAIL_S):
        return None
    gaps = [(q.timestamp_s-p.timestamp_s, i) for i, (p, q) in
            enumerate(zip(left, left[1:]), 1) if a.last_read <= p.frame_id < stop]
    if gaps:
        gap, cut = max(gaps)
        cadence = np.median(np.diff([r.timestamp_s for r in left]))
        if gap > 1.5 * cadence and plausible(left[:cut], right):
            return left[:cut]
    return None


def stitch(segments, reserved):
    """Return (frame, old ID) -> new ID and the number of withheld fragments."""
    groups = defaultdict(list)
    for part in segments:
        groups[part.team, part.number].append(part)
    result = {}
    conflicts = 0
    used = set(reserved)
    for (team, digits), parts in sorted(groups.items()):
        parts.sort(key=lambda p: p.rows[0].frame_id)
        # Resolve overlaps before linking. Even a strong majority cannot establish
        # which of two simultaneous players owns the same team/number pair.
        withheld, trimmed = set(), {}
        for i, a in enumerate(parts):
            for j in range(i+1, len(parts)):
                b = parts[j]
                if b.rows[0].frame_id > a.rows[-1].frame_id:
                    break
                shorter = trim_tail(a, b)
                if shorter is None:
                    withheld.update((i, j))
                elif i not in trimmed:
                    trimmed[i] = shorter
        conflicts += len(withheld)
        previous = None
        serial = 0
        for i, part in enumerate(parts):
            if i in withheld:
                previous = None
                continue
            rows = trimmed.get(i, part.rows)
            if previous is None or not plausible(previous, rows):
                serial += 1
                identity = f"{team}#{digits}" + (f"-{serial}" if serial > 1 else "")
                while identity in used:
                    serial += 1
                    identity = f"{team}#{digits}-{serial}"
                used.add(identity)
            for row in rows:
                result[row.frame_id, row.temp_track_id] = identity
            previous = rows
    return result, conflicts
