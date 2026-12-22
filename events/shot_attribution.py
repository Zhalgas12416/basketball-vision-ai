"""Resolve a shooter from a unique observed release and a supported jersey."""

from collections import defaultdict
from math import hypot

import numpy as np

from adapters.video import iter_frames
from identification.blue_jersey import read_single_blue_digit


def _proximity(ball, player):
    x, y, right, bottom = (player[field] for field in ("x1", "y1", "x2", "y2"))
    height = bottom-y
    dx = max(x-ball["raw_u"], ball["raw_u"]-right, 0)
    dy = max(y-height*.22-ball["raw_v"], ball["raw_v"]-y-height*.48, 0)
    return hypot(dx, dy)/height


def release_support(event, balls, players):
    """Require two fresh close observations and a subsequent upward separation."""
    observed = [ball for ball in balls if ball["accepted"]
                and event["timestamp_s"]-1.8 <= ball["timestamp_s"] < event["timestamp_s"]]
    candidates = defaultdict(list)
    for previous, current, following in zip(observed, observed[1:], observed[2:]):
        if (current["timestamp_s"]-previous["timestamp_s"] > .12
                or following["timestamp_s"]-current["timestamp_s"] > .3):
            continue
        for track, player in players.get(current["frame_id"], {}).items():
            old = players.get(previous["frame_id"], {}).get(track)
            later = players.get(following["frame_id"], {}).get(track)
            if (old is None or later is None or any(row["team"] != event["team"] for row in (old, player, later))
                    or len({row["segment"] for row in (old, player, later)}) != 1):
                continue
            close = max(_proximity(previous, old), _proximity(current, player))
            separation = _proximity(following, later) - close
            rise = (current["raw_v"]-following["raw_v"])/(player["y2"]-player["y1"])
            if close <= .25 and separation >= .18 and rise >= .15:
                candidates[track].append((previous, current, following))
    if len(candidates) != 1:
        return None
    track, releases = next(iter(candidates.items()))
    return track, releases[-1]


def flight_support(event, balls, release, height):
    """Check observed upward and downward motion between the release and rim."""
    rim = next((row for row in event["evidence"]
                if row["kind"] in ("above_rim_descent", "near_rim", "rim_crossing") and row.get("ball_u") is not None), None)
    if rim is None:
        return []
    start = release[-1]["timestamp_s"]
    flight = [ball for ball in balls if ball["accepted"] and start <= ball["timestamp_s"] < rim["timestamp_s"]]
    if len(flight) < 4:
        return []
    points = [(ball["timestamp_s"], ball["raw_u"], ball["raw_v"]) for ball in flight]
    points.append((rim["timestamp_s"], rim["ball_u"], rim["ball_v"]))
    times, horizontal, vertical = np.asarray(points).T
    if max(np.diff(times)) > .45:
        return []
    apex = int(np.argmin(vertical))
    if min(vertical[0], vertical[-1])-vertical[apex] < .15*height:
        return []
    direction = np.sign(horizontal[-1]-horizontal[0])
    if direction and (direction*np.diff(horizontal) < -.14*height).any():
        return []
    return flight


def _identity(track_rows, votes, team):
    saved = {player["persistent_id"] for player in track_rows if player["persistent_id"] is not None}
    possible = {f"{team}#{vote['digit']}" for vote in votes}
    if len(saved) == 1:
        player = next(iter(saved))
        if player.startswith(f"{team}#") and (not possible or possible == {player.split("-")[0]}):
            return player
    if not saved and len(possible) == 1 and len(votes) >= 4:
        if votes[-1]["timestamp_s"]-votes[0]["timestamp_s"] >= .25:
            return next(iter(possible))
    return None


def attribute_scoreboard_shots(events, balls, players, video, blue_team):
    """Use targeted source crops without changing the persistent identity timeline."""
    by_frame, by_track = defaultdict(dict), defaultdict(list)
    for player in players:
        key = player["temp_track_id"]
        by_frame[player["frame_id"]][key] = player
        by_track[key].append(player)
    requests, targets = [], defaultdict(dict)
    for event in events:
        if (event["event_type"] != "SHOT_ATTEMPT" or event["status"] != "CONFIRMED"
                or event["player_id"] is not None
                or not any(row["kind"] == "scoreboard_increase" for row in event["evidence"])):
            continue
        result = release_support(event, balls, by_frame)
        if result is None:
            continue
        track, release = result
        key = release[1]["frame_id"]
        shooter = by_frame[key][track]
        flight = flight_support(event, balls, release, shooter["y2"]-shooter["y1"])
        if not flight:
            continue
        segment = shooter["segment"]
        rows = [row for row in by_track[track] if row["segment"] == segment and row["team"] == event["team"]
                and abs(row["timestamp_s"]-release[1]["timestamp_s"]) <= 1.6]
        requests.append((event, track, release, flight, rows))
        if event["team"] == blue_team:
            for row in rows:
                if row["frame_id"] % 3 == 0:
                    targets[row["frame_id"]][track] = row
    votes = {}
    if targets:
        start = min(row["timestamp_s"] for row in targets[min(targets)].values())
        end = max(row["timestamp_s"] for row in targets[max(targets)].values())
        seen = set()
        for frame in iter_frames(video, start, end + 1e-7, frame_ids=targets):
            seen.add(frame.frame_id)
            for track, row in targets[frame.frame_id].items():
                if abs(frame.timestamp_s-row["timestamp_s"]) > 1e-6:
                    raise ValueError("Shooter crop does not match the native track")
                box = tuple(round(row[k]) for k in ("x1", "y1", "x2", "y2"))
                result = read_single_blue_digit(np.asarray(frame.image.crop(box)))
                if result is not None:
                    digit, score, margin = result
                    votes[frame.frame_id, track] = dict(kind="shooter_jersey", digit=digit, score=score, margin=margin,
                                                       frame_id=frame.frame_id, timestamp_s=frame.timestamp_s)
        if seen != targets.keys():
            raise ValueError("Source does not cover all shooter crop requests")
    credited = 0
    for event, track, release, flight, rows in requests:
        reads = [votes[row["frame_id"], track] for row in rows if (row["frame_id"], track) in votes]
        identity = _identity(rows, reads, event["team"])
        if identity is None or any(p["temp_track_id"] != track and p["persistent_id"] is not None
                                  and p["persistent_id"].split("-")[0] == identity.split("-")[0]
                                  for row in rows for p in by_frame[row["frame_id"]].values()):
            continue
        event.update(player_id=identity, shooter_track_id=track)
        event["evidence"].extend(dict(kind="shooter_release", frame_id=row["frame_id"], timestamp_s=row["timestamp_s"],
                                      ball_u=row["raw_u"], ball_v=row["raw_v"]) for row in release)
        event["evidence"].extend(dict(kind="shooter_flight", frame_id=row["frame_id"], timestamp_s=row["timestamp_s"],
                                      ball_u=row["raw_u"], ball_v=row["raw_v"]) for row in flight[1:])
        event["evidence"].extend(reads)
        if not reads:
            named = next(row for row in rows if row["persistent_id"] == identity)
            event["evidence"].append(dict(kind="shooter_persistent_id", frame_id=named["frame_id"],
                                          timestamp_s=named["timestamp_s"], player_id=identity))
        credited += 1
    return dict(release_candidates=len(requests), sampled_crops=sum(map(len, targets.values())), attributed=credited)
