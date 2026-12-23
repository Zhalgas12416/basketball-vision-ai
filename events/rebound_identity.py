"""Read a rebounder's jersey before control on a continuous native track."""

from collections import defaultdict
from math import hypot, isfinite

import numpy as np

from adapters.video import iter_frames
from events.shot_attribution import _identity
from identification.blue_jersey import read_single_blue_digit


def rebound_identity_window(track, rebound):
    start = rebound["end_timestamp_s"]
    rows = []
    for row in reversed(track):
        time = row["timestamp_s"]
        if time > start:
            continue
        if not rows and row["frame_id"] != rebound["end_frame_id"]:
            return []
        if row["team"] != rebound["team"] or start-time > 1.85:
            break
        if rows:
            later = rows[-1]
            height, later_height = row["y2"]-row["y1"], later["y2"]-later["y1"]
            dx = (row["x1"]+row["x2"]-later["x1"]-later["x2"])/2
            dy = row["y2"]-later["y2"]
            if (later["timestamp_s"]-time > .12 or row["segment"] != later["segment"]
                    or min(height, later_height) < .75*max(height, later_height)
                    or hypot(dx, dy) > .24*min(height, later_height)):
                break
        rows.append(row)
    return list(reversed(rows))


def rebound_identity(rows, votes, by_frame, rebound):
    """Require native jersey consensus along the observed possession track."""
    if len(votes) < 4 or votes[-1]["timestamp_s"]-votes[0]["timestamp_s"] < .25:
        return None
    frames = {row["frame_id"]: row["timestamp_s"] for row in rows}
    vote_frames = [row["frame_id"] for row in votes]
    if vote_frames != sorted(set(vote_frames)) or any(
            frames.get(row["frame_id"]) != row["timestamp_s"] or row["frame_id"] % 3
            or row["digit"] not in tuple("0123456789") or not isfinite(row["score"]) or row["score"] < .78
            or not isfinite(row["margin"]) or row["margin"] < .035 for row in votes):
        return None
    name = _identity(rows, votes, rebound["team"])
    if name is None:
        return None
    for frame in frames:
        if any(player["temp_track_id"] != rebound["temporary_track_id"] and player["persistent_id"] is not None
               and player["persistent_id"].split("-")[0] == name.split("-")[0] for player in by_frame[frame]):
            return None
    return name


def attribute_rebound_jerseys(video, rebounds, players, team):
    by_track, by_frame = defaultdict(list), defaultdict(list)
    for player in players:
        by_track[player["temp_track_id"]].append(player)
        by_frame[player["frame_id"]].append(player)
    targets, candidates = defaultdict(dict), []
    for rebound in rebounds:
        if rebound["player_id"] is not None or rebound["team"] != team:
            continue
        track = rebound["temporary_track_id"]
        rows = rebound_identity_window(by_track[track], rebound)
        candidates.append((rebound, rows))
        for row in rows:
            if row["frame_id"] % 3 == 0:
                targets[row["frame_id"]][track] = row
    if not targets:
        return 0

    reads, seen = {}, set()
    start = by_frame[min(targets)][0]["timestamp_s"]
    end = by_frame[max(targets)][0]["timestamp_s"]
    for frame in iter_frames(video, start, end+1e-7, frame_ids=targets):
        seen.add(frame.frame_id)
        for track, row in targets[frame.frame_id].items():
            if abs(row["timestamp_s"]-frame.timestamp_s) > 1e-6:
                raise ValueError("Rebound jersey crop differs from the native track")
            box = tuple(round(row[edge]) for edge in ("x1", "y1", "x2", "y2"))
            result = read_single_blue_digit(np.asarray(frame.image.crop(box)))
            if result is not None:
                digit, score, margin = result
                reads[frame.frame_id, track] = dict(kind="rebound_jersey", frame_id=frame.frame_id,
                                                     timestamp_s=frame.timestamp_s, digit=digit, score=score,
                                                     margin=margin)
    if seen != targets.keys():
        raise ValueError("Source does not cover all rebound jersey crops")
    for rebound, rows in candidates:
        track = rebound["temporary_track_id"]
        votes = [reads[row["frame_id"], track] for row in rows if (row["frame_id"], track) in reads]
        if votes:
            name = rebound_identity(rows, votes, by_frame, rebound)
            if name is not None:
                rebound["player_id"] = name
                rebound["evidence"].extend(votes)
    return sum(map(len, targets.values()))
