"""Recover offline aliases after a fresh, independent two-digit confirmation."""

from collections import defaultdict

import cv2
import numpy as np

from adapters.base_tracker import Observation
from configs import config
from identification.kit_identity import read_dark_pair
from identification.recovery_identity import resolve
from identification.recovery_jersey import _library
from identification.teams import torso_feature
from identification.track_stitcher import split_track


# Clip-local re-entry horizon for the opt-in replay.
MAX_REENTRY_GAP_S = 6.


def _observation(row):
    return Observation(row["clip_id"], row["frame_id"], row["timestamp_s"], "player",
                       row["box"], "manual", temp_track_id=row["temp_track_id"])


def reacquire_jerseys(rows, frames, *, read_spacing):
    """Augment only offline IDs. Source and returning track must confirm separately."""
    tracks, anchors, sightings = defaultdict(list), defaultdict(set), defaultdict(set)
    for row in rows:
        track = row["temp_track_id"]
        tracks[track].append(row)
        if row["prior_team"] and row["number_read"]:
            sightings[f'{row["prior_team"]}#{row["number_read"]}'].add(track)
        player_id = row["player_id"]
        if "#" in player_id:
            anchors[player_id.split("-")[0]].add(track)

    targets = {}
    for track, items in tracks.items():
        if any("#" in r["player_id"] or "#" in r["live_id"] for r in items):
            continue
        clues = {(r["prior_team"], r["number_read"]) for r in items if r["number_read"]}
        if len(clues) != 1:
            continue
        team, digits = next(iter(clues))
        if not team or len(digits) != 2 or not digits.isdigit():
            continue
        if any(r["prior_team"] != team for r in items):
            continue
        identity = f"{team}#{digits}"
        owners = anchors.get(identity, ())
        if len(owners) != 1:
            continue
        owner = next(iter(owners))
        gap = items[0]["timestamp_s"] - tracks[owner][-1]["timestamp_s"]
        if not 0 < gap <= MAX_REENTRY_GAP_S:
            continue
        if sightings[identity] - {owner, track}:
            continue
        if {r["player_id"] for r in tracks[owner] if "#" in r["player_id"]} != {identity}:
            continue
        if len(list(split_track([_observation(r) for r in items]))) != 1:
            continue
        targets[track] = identity, owner

    if not targets:
        return []

    anchor_tracks = {owner for _, owner in targets.values()}
    by_frame = defaultdict(list)
    for owner in anchor_tracks:
        for row in tracks[owner]:
            if row["vote"] and row["number_read"] and "#" in row["player_id"]:
                by_frame[row["frame_id"]].append((row, True))
    for track in targets:
        for row in tracks[track]:
            by_frame[row["frame_id"]].append((dict(row), False))

    kits, replay = defaultdict(dict), defaultdict(list)
    last = {}
    templates = _library()
    for frame in frames:
        if frame.frame_id not in by_frame:
            continue
        rgb = np.asarray(frame.image)
        for row, anchor in by_frame[frame.frame_id]:
            track = row["temp_track_id"]
            if not anchor:
                replay[track].append(row)
                if not row["number_read"] and row["timestamp_s"] - last.get(track, -float("inf")) < read_spacing:
                    continue
                last[track] = row["timestamp_s"]
                x, y, r, b = map(round, row["box"])
                crop = rgb[max(0, y):b, max(0, x):r]
                if not row["number_read"]:
                    digits, score, _ = read_dark_pair(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), templates)
                    row.update(number_read=digits, read_score=score)
                if not row["number_read"]:
                    continue
                sample = cv2.resize(crop[:max(1, len(crop)//2)], (20, 24), interpolation=cv2.INTER_AREA)
                row["signature"] = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY).tobytes()
            feature = torso_feature(frame.image, _observation(row), frame.image.size)
            if feature is not None:
                x, y, v = feature
                kits[track][row["frame_id"]] = np.array([v*x, v*y, v])

    changes = []
    for track, (identity, owner) in targets.items():
        trial = replay[track]
        digits = identity.split("#")[1]
        if len(trial) != len(tracks[track]) or any(r["number_read"] not in (None, digits) for r in trial):
            continue
        resolve(trial)
        votes = [r["frame_id"] for r in trial if r["vote"]]
        matched_kit = [kits[track][frame] for frame in votes if frame in kits[track]]
        anchor_kit = list(kits[owner].values())
        if min(len(matched_kit), len(anchor_kit)) < config.PLAYER_KIT_MIN_SAMPLES:
            continue
        distance = float(np.linalg.norm(np.median(matched_kit, axis=0) - np.median(anchor_kit, axis=0)))
        if distance > config.PLAYER_KIT_NOISE:
            continue
        confirmed = [(a, b) for a, b in zip(tracks[track], trial, strict=True) if b["player_id"] == identity]
        for row, candidate in confirmed:
            row.update(player_id=identity, identity_confidence=candidate["identity_confidence"])
        if confirmed:
            changes.append(dict(player_id=identity, anchor_track=owner, return_track=track,
                                vote_frames=votes, kit_distance=distance,
                                offline_rows_added=len(confirmed)))
    return changes
