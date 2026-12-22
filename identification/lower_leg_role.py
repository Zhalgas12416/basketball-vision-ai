"""Opt-in possession veto for sustained dark clothing below the knees."""

from collections import defaultdict, deque
from statistics import median

import numpy as np

from adapters.base_tracker import Observation
from adapters.video import iter_frames
from identification.track_stitcher import split_track


def dark_lower_leg_fraction(rgb, box):
    x, y, right, bottom = box
    width, height = right - x, bottom - y
    leg = rgb[round(y + .68*height):round(y + .81*height),
              round(x + .25*width):round(x + .75*width)]
    return float((leg.max(axis=2) < 64).mean()) if leg.size else None


def lower_leg_vetoes(frames, rows, video):
    """Return native (frame ID, temporary track ID) keys from a trailing window."""
    native = sorted(frames)[::4]
    scores = {}
    captured = iter_frames(video, frames[native[0]]["timestamp_s"],
                           frames[native[-1]]["timestamp_s"] + 1e-7, every=4)
    for fid, frame in zip(native, captured, strict=True):
        expected = frames[fid]
        if (frame.frame_id != fid or abs(frame.timestamp_s - expected["timestamp_s"]) > 1e-6
                or frame.image.size != (expected["width"], expected["height"])):
            raise ValueError(f"Role sample does not match native frame {fid}")
        rgb = np.asarray(frame.image)
        for row in rows[fid]:
            scores[fid, row["temp_track_id"]] = dark_lower_leg_fraction(rgb, row["box"])

    tracks = defaultdict(list)
    for fid in sorted(rows):
        for row in rows[fid]:
            track = row["temp_track_id"]
            tracks[track].append(Observation(row["clip_id"], fid, row["timestamp_s"], "player",
                                             tuple(row["box"]), row["original_source"], temp_track_id=track))
    vetoes = set()
    for track, observations in tracks.items():
        for fragment in split_track(observations):
            history = deque()
            for row in fragment:
                at = row.timestamp_s
                while history and at - history[0][0] > .8:
                    history.popleft()
                score = scores.get((row.frame_id, track))
                if score is not None:
                    history.append((at, score))
                if len(history) >= 6 and median(value for _, value in history) >= .42:
                    vetoes.add((row.frame_id, track))
    return vetoes
