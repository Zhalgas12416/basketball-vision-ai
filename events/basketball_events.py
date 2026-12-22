"""Recognize clip-local basketball events from aligned, observed ball evidence.

Coordinates use native image pixels. Confidence is a heuristic evidence score.
A single-camera rim crossing suggests an outcome and remains reviewable.
"""
from math import hypot, isfinite

from configs import config


FLIGHT_STATES = {"IN_FLIGHT", "UNASSIGNED", "FREE"}
CONTROL_STATES = {"PLAYER_CONTROL", "CONFIRMED_IDENTITY", "CONFIRMED_PLAYER"}
SHOT_MAX_S = 2.5


def _point(frame):
    u, v = frame.get("ball_u"), frame.get("ball_v")
    if u is None or v is None:
        return None
    if not isfinite(u) or not isfinite(v):
        raise ValueError("Observed ball coordinates must be finite")
    return u, v


def _evidence(frame, kind):
    u, v = frame.get("native_ball", (frame.get("ball_u"), frame.get("ball_v")))
    return dict(kind=kind, frame_id=frame["frame_id"], timestamp_s=frame["timestamp_s"], ball_u=u, ball_v=v)


def _event(kind, start, end, *, status, confidence, evidence, recipient=None, outcome=None, points=None):
    return dict(event_type=kind, status=status, timestamp_s=start["timestamp_s"],
                end_timestamp_s=end["timestamp_s"], start_frame_id=start["frame_id"],
                end_frame_id=end["frame_id"], player_id=start["controller"],
                recipient_id=recipient, team=start.get("controller_team"),
                confidence=confidence, outcome=outcome, points=points, evidence=evidence)


def _control(frame):
    return frame.get("controller") if frame["state"] in CONTROL_STATES and _point(frame) else None


def _pass(start, flight, end):
    if (sum(frame["state"] in FLIGHT_STATES for frame in flight) < config.PASS_MIN_FLIGHT_FRAMES
            or end["timestamp_s"] - start["timestamp_s"] > config.PASS_MAX_S
            or not _control(end) or _control(end) == _control(start)):
        return None
    team = start.get("controller_team")
    if not team or team != end.get("controller_team"):
        return None

    begin, finish = _point(start), _point(end)
    travelled = hypot(finish[0] - begin[0], finish[1] - begin[1])
    # Distinguish a tracked flight from detector jitter or a stationary handoff.
    if travelled < 20:
        return None
    path = [begin, *map(_point, flight), finish]
    step_sum = sum(hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:]))
    middle = any(.2 * travelled <= hypot(p[0] - begin[0], p[1] - begin[1]) <= .8 * travelled
                 for p in path[1:-1])
    if not middle or step_sum > 1.5 * travelled:
        return None
    return _event("PASS", start, end, status="CONFIRMED", confidence=.8,
                  recipient=end["controller"],
                  evidence=[_evidence(start, "release"),
                            *(_evidence(f, "observed_flight" if f["state"] in FLIGHT_STATES else "receipt_pending")
                              for f in flight),
                            _evidence(end, "receipt")])


def _shot(start, flight, hoop):
    flight = [frame for frame in flight if frame["state"] in FLIGHT_STATES]
    if hoop is None or len(flight) < 2:
        return None
    left, top, right, bottom = hoop
    rim = (top + bottom) / 2
    width = right - left
    center = (left + right) / 2
    launch = _point(start)
    arch = [f for f in flight if _point(f)[1] <= rim - .35 * width
            and abs(_point(f)[0] - center) <= 1.5 * width
            and launch[1] - _point(f)[1] >= .65 * width]
    if not arch:
        return None
    apex = min(arch, key=lambda f: _point(f)[1])
    descent = [f for f in flight if f["timestamp_s"] >= apex["timestamp_s"]]
    outcome = "UNKNOWN"
    last = flight[-1]
    evidence = [_evidence(start, "release"), _evidence(apex, "observed_apex")]
    for above, below in zip(descent, descent[1:]):
        x1, y1 = _point(above)
        x2, y2 = _point(below)
        if not y1 < rim <= y2:
            continue
        cross_x = x1 + (x2 - x1) * (rim - y1) / (y2 - y1)
        if left + .12 * width <= cross_x <= right - .12 * width:
            outcome = "MADE"
        elif .25 * width <= abs(cross_x - center) - width / 2 <= 1.5 * width:
            outcome = "MISSED"
        evidence += [_evidence(above, "before_rim_height"), _evidence(below, "after_rim_height")]
        last = below
        break

    # Oracle inputs may supply an independently labeled outcome at release.
    # Normal pipeline inputs omit both annotation fields.
    oracle_outcome = start.get("shot_outcome")
    verified = oracle_outcome in ("MADE", "MISSED") and oracle_outcome == outcome
    points = start.get("point_value") if verified and outcome == "MADE" else None
    if points not in (1, 2, 3) or isinstance(points, bool):
        points = None
    if verified:
        evidence.append(_evidence(start, "matching_annotated_outcome"))
    return _event("SHOT_ATTEMPT", start, last, status="CONFIRMED" if verified else "REVIEW",
                  confidence=.9 if verified else .55 if outcome != "UNKNOWN" else .35,
                  outcome=outcome, points=points, evidence=evidence)


POSSESSION_TRANSITIONS = {"POSSESSION_ACQUISITION", "POSSESSION_RELEASE"}


def possession_transitions(frames):
    """Report directly observed boundaries of stable, named control."""
    for first, middle, last in zip(frames, frames[1:], frames[2:]):
        if (last["frame_id"] - first["frame_id"] != 2
                or middle["frame_id"] - first["frame_id"] != 1
                or max(middle["timestamp_s"] - first["timestamp_s"],
                       last["timestamp_s"] - middle["timestamp_s"]) > config.CONTROL_MAX_STEP_S
                or not all(_point(frame) is not None for frame in (first, middle, last))):
            continue
        owner = _control(middle)
        if not owner or middle.get("controller_team") not in ("A", "B"):
            continue
        if first["state"] in FLIGHT_STATES and _control(last) == owner:
            event = _event("POSSESSION_ACQUISITION", middle, middle, status="CONFIRMED", confidence=.8,
                           evidence=[_evidence(first, "observed_uncontrolled_ball"),
                                     _evidence(middle, "control_acquired"), _evidence(last, "control_retained")])
            yield event
        elif _control(first) == owner and last["state"] in FLIGHT_STATES:
            yield _event("POSSESSION_RELEASE", middle, middle, status="CONFIRMED", confidence=.8,
                         evidence=[_evidence(first, "prior_control"), _evidence(middle, "last_control"),
                                   _evidence(last, "observed_uncontrolled_ball")])


def crosses_rim_laterally(start, end, hoop):
    left, _, right, _ = hoop
    margin = 2.5 * (right - left)
    lo, hi = sorted((_point(start)[0], _point(end)[0]))
    return lo < left - margin and hi > right + margin


def recognize_events(frames, hoop=None):
    """Yield events from ordered frame mappings and one optional native rim box.

    Supply observed ball_u/ball_v only. Missing, contested and temporally
    discontinuous observations break the flight. A completed shot-shaped
    flight takes precedence over labeling a nearby recovery as a pass.
    A lateral transfer between distant teammates can pass in front of the
    rim in projection and retain its pass label when the rim outcome is unresolved.
    """
    if hoop is not None:
        if len(hoop) != 4 or not all(map(isfinite, hoop)) or hoop[2] <= hoop[0] or hoop[3] <= hoop[1]:
            raise ValueError("Expected a nonempty native rim box (left, top, right, bottom)")
    start = preceding = None
    flight = []
    for frame in frames:
        now = frame["timestamp_s"]
        if not isfinite(now) or (preceding is not None and
                (now <= preceding["timestamp_s"] or frame["frame_id"] <= preceding["frame_id"])):
            raise ValueError("Events require increasing frame IDs and timestamps")
        observed = _point(frame)
        control = _control(frame)
        pause = preceding is not None and now - preceding["timestamp_s"] > config.CONTROL_MAX_STEP_S
        in_flight = frame["state"] in FLIGHT_STATES
        pending_receipt = bool(flight) and frame["state"] == "PENDING"
        if start is not None and (pause or control or not observed or not (in_flight or pending_receipt)
                                  or now - start["timestamp_s"] > SHOT_MAX_S):
            shot = _shot(start, flight, hoop)
            event = shot
            if not pause and control and (shot is None or
                    (shot["outcome"] == "UNKNOWN" and crosses_rim_laterally(start, frame, hoop))):
                event = _pass(start, flight, frame) or shot
            if (event is None and not pause and control and flight
                    and {start.get("controller_team"), frame.get("controller_team")} == {"A", "B"}
                    and now - start["timestamp_s"] <= config.PASS_MAX_S):
                event = _event("TURNOVER", start, frame, status="REVIEW", confidence=None,
                               recipient=control, evidence=[_evidence(start, "prior_control"),
                               _evidence(flight[0], "observed_flight"), _evidence(frame, "opponent_control")])
                event["recipient_team"] = frame["controller_team"]
            if event:
                yield event
            start, flight = None, []
        if control:
            start = frame
        elif start is not None:
            flight.append(frame)
        preceding = frame
    if start is not None:
        event = _shot(start, flight, hoop)
        if event:
            yield event

def review_temporary_events(frames, hoop=None):
    """Surface observed passes and shot releases with unresolved actors."""
    temporary = {f["frame_id"]: f for f in frames
                 if f.get("possession_status") == "TEMPORARY_IDENTITY" and f["state"] == "PLAYER_CONTROL"
                 and f.get("temporary_track_id") and f.get("controller_team") in ("A", "B")}
    if not temporary:
        return
    by_frame = {f["frame_id"]: f for f in frames}
    replay = (dict(f, controller=("temporary", f["temporary_track_id"]), shot_outcome=None, point_value=None)
              if f["frame_id"] in temporary
              else f for f in frames)
    for candidate in recognize_events(replay, hoop):
        start, end = candidate["start_frame_id"], candidate["end_frame_id"]
        if candidate["event_type"] == "SHOT_ATTEMPT" and start in temporary:
            candidate.update(player_id=None, shooter_track_id=temporary[start]["temporary_track_id"])
            yield candidate
        if candidate["event_type"] != "PASS":
            continue
        if start not in temporary and end not in temporary:
            continue
        sender, receiver = by_frame[start], by_frame[end]
        source_track, target_track = sender.get("temporary_track_id"), receiver.get("temporary_track_id")
        if not source_track or not target_track or source_track == target_track:
            continue
        candidate.update(status="REVIEW", confidence=None, player_id=sender.get("controller"),
                         recipient_id=receiver.get("controller"), sender_track_id=source_track,
                         recipient_track_id=target_track)
        yield candidate


def review_rim_approaches(frames, hoop, attributed_events):
    """Send clear observed rim approaches with unknown release to video review."""
    if hoop is None:
        return
    left, top, right, bottom = hoop
    width = right - left
    center, rim = (left + right) / 2, (top + bottom) / 2
    supported = []
    reported = False
    for frame in frames:
        point = _point(frame)
        if _control(frame) or (point is not None and
                (abs(point[0] - center) > 2.5 * width or point[1] > rim + 1.5 * width)):
            reported = False
        if reported:
            continue
        close = (point is not None and frame["state"] in FLIGHT_STATES
                 and abs(point[0] - center) <= 1.5 * width
                 and rim - 3 * width <= point[1] <= rim + .3 * width)
        if not close:
            supported.clear()
            continue
        if supported and frame["timestamp_s"] - supported[-1]["timestamp_s"] > config.CONTROL_MAX_STEP_S:
            supported.clear()
        supported.append(frame)
        if len(supported) < 6 or point[1] < rim - .40 * width:
            continue
        apex = min(supported, key=lambda row: _point(row)[1])
        if point[1] - _point(apex)[1] < .65 * width:
            continue
        first, last = apex["frame_id"], frame["frame_id"]
        if not any(e["start_frame_id"] <= last and e["end_frame_id"] >= first for e in attributed_events):
            yield _event("SHOT_ATTEMPT", dict(apex, controller=None, controller_team=None), frame,
                         status="REVIEW", confidence=.35, outcome="UNKNOWN",
                         evidence=[_evidence(apex, "unattributed_apex"), _evidence(frame, "near_rim")])
        reported = True
        supported.clear()

def review_sparse_rim_crossings(frames, hoop, events, *, include_recovered=False):
    """Flag observed descent on both sides of a brief rim-height gap."""
    if hoop is None:
        return
    left, top, right, bottom = hoop
    width = right - left
    center, rim = (left + right) / 2, (top + bottom) / 2
    recent = []
    crossing = None
    for frame in frames:
        point = _point(frame)
        now = frame["timestamp_s"]
        if point is None and frame["state"] == "MISSING":
            continue
        if point is None or frame["state"] not in FLIGHT_STATES or abs(point[0] - center) > .9 * width:
            recent.clear()
            crossing = None
            continue
        if crossing:
            before, above, below = crossing
            if now - below["timestamp_s"] > .30 or point[1] < rim:
                crossing = None
            elif point[1] - _point(below)[1] >= .18 * width:
                if not any(event["event_type"] == "SHOT_ATTEMPT"
                           and event["start_frame_id"] <= frame["frame_id"]
                           and event["end_frame_id"] >= before["frame_id"] for event in events):
                    yield _event("SHOT_ATTEMPT", dict(before, controller=None, controller_team=None), frame,
                                 status="REVIEW", confidence=None, outcome="UNKNOWN",
                                 evidence=[_evidence(before, "above_rim_descent"),
                                           _evidence(above, "last_observed_above_rim"),
                                           _evidence(below, "first_observed_below_rim"),
                                           _evidence(frame, "below_rim_descent")])
                crossing = None
        if recent:
            above = recent[-1]
            gap = now - above["timestamp_s"]
            recovered = include_recovered and any(
                row.get("ball_source") == "rim_foreground" for row in (above, frame))
            minimum_gap = 0 if recovered else config.CONTROL_MAX_STEP_S
            if (minimum_gap < gap <= .30
                    and rim - 1.25 * width <= _point(above)[1] < rim <= point[1] <= rim + width):
                before = next((item for item in reversed(recent[:-1])
                               if _point(above)[1] - _point(item)[1] >= .18 * width
                               and above["timestamp_s"] - item["timestamp_s"] <= .20), None)
                if before is not None:
                    crossing = (before, above, frame)
        recent = [row for row in recent if now - row["timestamp_s"] <= .20]
        recent.append(frame)


def review_rebounds(frames, events):
    """Propose the first observed recovery after a confirmed miss."""
    shots = sorted((e for e in events if e["event_type"] == "SHOT_ATTEMPT"),
                   key=lambda e: e["start_frame_id"])
    by_frame = {row["frame_id"]: i for i, row in enumerate(frames)}
    for index, shot in enumerate(shots):
        if shot["status"] != "CONFIRMED" or shot["outcome"] != "MISSED" or not shot["team"]:
            continue
        end_index = by_frame[shot["end_frame_id"]]
        miss = previous = frames[end_index]
        next_shot = shots[index + 1]["start_frame_id"] if index + 1 < len(shots) else float("inf")
        flight = None
        for row in frames[end_index + 1:]:
            now = row["timestamp_s"]
            if (row["frame_id"] >= next_shot or now - miss["timestamp_s"] > 2.
                    or now - previous["timestamp_s"] > config.CONTROL_MAX_STEP_S):
                break
            if not _point(row):
                break
            previous = row
            if row["state"] in FLIGHT_STATES:
                flight = row
                continue
            if row["state"] == "PENDING" and flight is not None:
                continue
            if row["state"] in CONTROL_STATES and flight is not None:
                player = _control(row)
                temp = row.get("temporary_track_id")
                team = row.get("controller_team")
                if (player or temp) and team in ("A", "B"):
                    candidate = _event(
                        "REBOUND", dict(miss, controller=player, controller_team=team), row,
                        status="REVIEW", confidence=None,
                        outcome="OFFENSIVE" if team == shot["team"] else "DEFENSIVE",
                        evidence=[_evidence(miss, "confirmed_miss"), _evidence(flight, "observed_loose_ball"),
                                  _evidence(row, "observed_recovery")])
                    candidate.update(temporary_track_id=temp, shot_start_frame_id=shot["start_frame_id"])
                    yield candidate
            break

def review_assists(frames, events):
    """Propose a direct pass-to-make sequence for scorer review."""
    indices = {r["frame_id"]: i for i, r in enumerate(frames)}
    passes = [e for e in events if e["event_type"] == "PASS" and e["status"] == "CONFIRMED"]
    for shot in events:
        if (shot["event_type"] != "SHOT_ATTEMPT" or shot["status"] != "CONFIRMED"
                or shot["outcome"] != "MADE" or not shot["player_id"] or not shot["team"]):
            continue
        preceding = [e for e in passes if e["end_frame_id"] <= shot["start_frame_id"]]
        if not preceding:
            continue
        latest = max(e["end_frame_id"] for e in preceding)
        candidates = [e for e in preceding if e["end_frame_id"] == latest]
        if len(candidates) != 1:
            continue
        transfer = candidates[0]
        if (transfer["recipient_id"] != shot["player_id"] or transfer["team"] != shot["team"]
                or not transfer["player_id"] or transfer["player_id"] == shot["player_id"]
                or not 0 <= shot["timestamp_s"] - transfer["end_timestamp_s"] <= 2.):
            continue
        lo, hi = indices.get(latest), indices.get(shot["start_frame_id"])
        if lo is None or hi is None:
            continue
        possession = frames[lo:hi + 1]
        if (any(_control(r) != shot["player_id"] or r.get("controller_team") != shot["team"] for r in possession)
                or any(b["timestamp_s"] - a["timestamp_s"] > config.CONTROL_MAX_STEP_S
                       for a, b in zip(possession, possession[1:]))):
            continue
        yield dict(event_type="ASSIST", status="REVIEW", confidence=None, outcome=None, points=None,
                   player_id=transfer["player_id"], recipient_id=shot["player_id"], team=shot["team"],
                   start_frame_id=transfer["start_frame_id"], timestamp_s=transfer["timestamp_s"],
                   end_frame_id=shot["end_frame_id"], end_timestamp_s=shot["end_timestamp_s"],
                   pass_event_id=transfer["event_id"], shot_event_id=shot["event_id"],
                   evidence=[_evidence(possession[0], "observed_receipt"),
                             _evidence(possession[-1], "observed_shot_release")])
