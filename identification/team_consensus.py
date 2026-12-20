"""Optional native-crop consensus for navy and white/green uniforms."""

from collections import defaultdict
from dataclasses import dataclass
import re

import cv2
import numpy as np

from configs import config
from configs.player_recovery import MAX_FORECAST


@dataclass(frozen=True)
class KitProfile:
    """OpenCV HSV ranges and minimum torso fractions for this uniform pair."""
    navy: tuple = ((90, 55, 0), (135, 255, 140))
    green: tuple = ((33, 65, 75), (85, 255, 255))
    white: tuple = ((0, 0, 130), (179, 75, 255))
    min_navy: float = .10
    min_green: float = .015
    min_white: float = .30
    window_s: float = .25


def _vote(crop, profile):
    if crop is None or min(crop.shape[:2]) < 10:
        return None
    h, w = crop.shape[:2]
    torso = crop[int(.2*h):int(.55*h), int(.18*w):int(.82*w)]
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    navy, green, white = (
        cv2.countNonZero(cv2.inRange(hsv, *bounds)) / hsv[..., 0].size
        for bounds in (profile.navy, profile.green, profile.white)
    )
    if navy >= profile.min_navy and white < profile.min_white and green < profile.min_green:
        return "A"
    if white >= profile.min_white and green >= profile.min_green and navy < profile.min_navy:
        return "B"
    return None


def classify(rows, crops, profile=KitProfile()):
    """Return N offline teams for N track rows and aligned BGR player crops.

    A prediction can inherit a nearby consensus but cannot cast a vote.
    Existing labels survive weak evidence. Confirmed jerseys always take priority.
    """
    if len(rows) != len(crops):
        raise ValueError("Expected one crop per track observation")
    teams = [r.get("team") for r in rows]
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if row.get("role") in ("referee", "official"):
            teams[i] = None
            continue
        jersey = re.fullmatch(r"([AB])#[0-9]{1,2}(?:-[0-9]+)?", row.get("player_id") or "")
        if jersey:
            teams[i] = jersey[1]
        if row.get("temp_track_id") is not None:
            groups[row.get("clip_id"), row["temp_track_id"]].append(i)

    for indices in groups.values():
        if all(teams[i] in ("A", "B") for i in indices):
            continue
        known = {teams[i] for i in indices if teams[i]}
        times = np.array([rows[i]["timestamp_s"] for i in indices])
        measured = np.array([rows[i].get("provenance") not in ("PROPAGATED", "PREDICTED") for i in indices])
        votes = np.array([_vote(crops[i], profile) if valid else None
                          for i, valid in zip(indices, measured)], dtype=object)
        for t, i in zip(times, indices):
            if teams[i] in ("A", "B"):
                continue
            dt = np.abs(times-t)
            local = votes[measured & (dt <= profile.window_s)]
            a, b = (np.count_nonzero(local == label) for label in ("A", "B"))
            if max(a, b) < config.TEAM_MIN_SAMPLES or max(a, b) < config.TEAM_MIN_AGREEMENT*len(local):
                continue
            winner = "A" if a > b else "B"
            if known and known != {winner}:
                continue
            if np.any((votes == winner) & (dt <= MAX_FORECAST)):
                teams[i] = winner
    return teams
