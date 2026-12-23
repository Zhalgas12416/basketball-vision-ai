"""Resolve a shooter from a unique observed release and a supported jersey."""

from collections import defaultdict
from itertools import takewhile
from math import hypot

import numpy as np

from adapters.video import iter_frames
from identification.blue_jersey import read_single_blue_digit
from identification.bright_jersey import read_bright_zero

DARK_ZERO_METHOD = "isolated_bright_zero"


def _proximity(ball, player):
    x, y, right, bottom = (player[field] for field in ("x1", "y1", "x2", "y2"))
    height = bottom-y
    dx = max(x-ball["raw_u"], ball["raw_u"]-right, 0)
    dy = max(y-height*.22-ball["raw_v"], ball["raw_v"]-y-height*.48, 0)
    return hypot(dx, dy)/height


def release_support(event, balls, players, *, sustained=False):
    """Require two fresh close observations and a subsequent upward separation."""
    observed = [ball for ball in balls if ball["accepted"]
                and event["timestamp_s"]-1.8 <= ball["timestamp_s"] < event["timestamp_s"]]
    candidates = defaultdict(list)
    for i, (previous, current, following) in enumerate(zip(observed, observed[1:], observed[2:])):
        time = current["timestamp_s"]
        if time-previous["timestamp_s"] > .12 or following["timestamp_s"]-time > .3:
            continue
        path = list(takewhile(lambda row: row["timestamp_s"]-time <= .3, observed[i+2:])) if sustained else [following]
        for track, player in players.get(current["frame_id"], {}).items():
            old = players.get(previous["frame_id"], {}).get(track)
            if (old is None or old["team"] != event["team"] or player["team"] != event["team"]
                    or old["segment"] != player["segment"]):
                continue
            close = max(_proximity(previous, old), _proximity(current, player))
            if close > .25:
                continue
            recent = current
            for following in path:
                later = players.get(following["frame_id"], {}).get(track)
                if (later is None or later["team"] != event["team"] or later["segment"] != player["segment"]
                        or (sustained and (following["timestamp_s"]-recent["timestamp_s"] > .12
                                           or following["raw_v"]-recent["raw_v"] > .04*(player["y2"]-player["y1"])))):
                    break
                separation = _proximity(following, later) - close
                rise = (current["raw_v"]-following["raw_v"])/(player["y2"]-player["y1"])
                if separation >= .18 and rise >= .15:
                    candidates[track].append((previous, current, following))
                    break
                recent = following
    if len(candidates) != 1:
        return None
    track, releases = next(iter(candidates.items()))
    return track, (releases[0] if sustained else releases[-1])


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


def _shot_launch(event, balls, players, *, sustained=False):
    result = release_support(event, balls, players, sustained=sustained)
    if result is None:
        return None
    track, release = result
    shooter = players[release[1]["frame_id"]][track]
    flight = flight_support(event, balls, release, shooter["y2"]-shooter["y1"])
    if flight:
        return track, release, flight
    return None


def with_recovered_launch(balls, observations):
    """Add native measurements to a private, shot-specific view of the ball timeline."""
    recovered = {row["frame_id"]: row for row in observations}
    return [recovered.get(ball["frame_id"], ball) for ball in balls]


def identity_rows(track_rows, shooter, *, dark_zero=False):
    """Allow later reads only while the dark-kit release track remains continuous."""
    center = shooter["timestamp_s"]
    local = [row for row in track_rows if row["team"] == shooter["team"]
             and row["segment"] == shooter["segment"] and -1.6 <= row["timestamp_s"]-center <= 1.6]
    if not dark_zero:
        return local
    before = [row for row in local if row["timestamp_s"] < center]
    after = []
    previous = center
    for row in track_rows:
        time = row["timestamp_s"]
        if time < center:
            continue
        if (time-center > 3.2 or time-previous > .15 or row["team"] != shooter["team"]
                or row["segment"] != shooter["segment"]):
            break
        after.append(row)
        previous = time
    return before + after


def attribute_scoreboard_shots(events, balls, players, video, blue_team, *, launch_camera=None, dark_zero_team=None):
    """Use targeted source crops without changing the persistent identity timeline."""
    by_frame, by_track = defaultdict(dict), defaultdict(list)
    for player in players:
        key = player["temp_track_id"]
        by_frame[player["frame_id"]][key] = player
        by_track[key].append(player)
    eligible, launches = [], {}
    for event in events:
        if (event["event_type"] != "SHOT_ATTEMPT" or event["status"] != "CONFIRMED"
                or event["player_id"] is not None
                or not any(row["kind"] == "scoreboard_increase" for row in event["evidence"])):
            continue
        eligible.append(event)
        launches[event["start_frame_id"]] = _shot_launch(event, balls, by_frame)
    recovered = {}
    if launch_camera is not None:
        from adapters.launch_foreground import recover_launches

        pending = [event for event in eligible if launches[event["start_frame_id"]] is None]
        recovered = recover_launches(video, launch_camera, balls, pending)
        for event in pending:
            start = event["start_frame_id"]
            if recovered.get(start):
                launches[start] = _shot_launch(event, with_recovered_launch(balls, recovered[start]), by_frame,
                                                sustained=True)

    requests, targets = [], defaultdict(dict)
    for event in eligible:
        key = event["start_frame_id"]
        launch = launches[key]
        if launch is None:
            continue
        track, release, flight = launch
        shooter = by_frame[release[1]["frame_id"]][track]
        rows = identity_rows(by_track[track], shooter)
        dark = event["team"] == dark_zero_team
        crop_rows = identity_rows(by_track[track], shooter, dark_zero=True) if dark else rows
        requests.append((event, track, release, flight, rows, crop_rows))
        if dark or event["team"] == blue_team:
            for row in crop_rows:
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
                crop = frame.image.crop(box)
                if row["team"] == dark_zero_team:
                    glyph = read_bright_zero(np.asarray(crop.convert("L")))
                    if glyph is not None:
                        votes[frame.frame_id, track] = dict(
                            kind="shooter_jersey", digit="0", method=DARK_ZERO_METHOD, glyph=glyph,
                            frame_id=frame.frame_id, timestamp_s=frame.timestamp_s)
                    continue
                result = read_single_blue_digit(np.asarray(crop))
                if result is not None:
                    digit, score, margin = result
                    votes[frame.frame_id, track] = dict(kind="shooter_jersey", digit=digit, score=score, margin=margin,
                                                       frame_id=frame.frame_id, timestamp_s=frame.timestamp_s)
        if seen != targets.keys():
            raise ValueError("Source does not cover all shooter crop requests")
    credited = 0
    for event, track, release, flight, rows, crop_rows in requests:
        reads = [votes[row["frame_id"], track] for row in crop_rows if (row["frame_id"], track) in votes]
        if reads:
            rows = crop_rows
        identity = _identity(rows, reads, event["team"])
        conflict = identity is not None and any(
            p["temp_track_id"] != track and p["persistent_id"] is not None
            and p["persistent_id"].split("-")[0] == identity.split("-")[0]
            for row in rows for p in by_frame[row["frame_id"]].values())
        key = event["start_frame_id"]
        if (identity is None or conflict) and key not in recovered:
            continue
        event["shooter_track_id"] = track
        event["evidence"].extend(dict(kind="shooter_release", frame_id=row["frame_id"], timestamp_s=row["timestamp_s"],
                                      ball_u=row["raw_u"], ball_v=row["raw_v"]) for row in release)
        event["evidence"].extend(dict(kind="shooter_flight", frame_id=row["frame_id"], timestamp_s=row["timestamp_s"],
                                      ball_u=row["raw_u"], ball_v=row["raw_v"]) for row in flight[1:])
        if identity is None or conflict:
            continue
        event["player_id"] = identity
        event["evidence"].extend(reads)
        if not reads:
            named = next(row for row in rows if row["persistent_id"] == identity)
            event["evidence"].append(dict(kind="shooter_persistent_id", frame_id=named["frame_id"],
                                          timestamp_s=named["timestamp_s"], player_id=identity))
        credited += 1
    summary = dict(release_candidates=len(requests), sampled_crops=sum(map(len, targets.values())), attributed=credited)
    return summary, recovered
