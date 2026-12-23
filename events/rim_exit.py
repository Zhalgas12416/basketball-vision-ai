"""Find continuous descents outside the rim and review the first subsequent control."""

from collections import defaultdict

from adapters.base_tracker import Observation
from events.possession import possessions


def outside_exit(event, geometry, balls_by_frame, supplements):
    """Require a witnessed passage beside and below the rim, without an earlier entry."""
    anchor = geometry[event["end_frame_id"]]["anchor_id"]
    samples = []
    for fid, ball in balls_by_frame.items():
        time = ball["timestamp_s"]
        if not event["timestamp_s"]-.65 <= time <= event["end_timestamp_s"]+.85:
            continue
        camera = geometry[fid]
        if camera["rim"] is None or camera["anchor_id"] != anchor:
            samples.append(None)
            continue
        if ball["accepted"]:
            u, v = ball["raw_u"], ball["raw_v"]
            kind = "outside_rim_observation"
        elif fid in supplements:
            u, v = supplements[fid]["ball_u"], supplements[fid]["ball_v"]
            kind = "outside_rim_foreground"
        else:
            continue
        left, top, right, bottom = camera["rim"]
        width = right-left
        x, y = (u-(left+right)/2)/width, (v-(top+bottom)/2)/width
        evidence = dict(kind=kind, frame_id=fid, timestamp_s=time, ball_u=u, ball_v=v)
        samples.append((time, x, y, evidence))

    previous = None
    trail = []
    for sample in samples:
        if sample is None:
            previous = None
            trail.clear()
            continue
        time, x, y, _ = sample
        if previous is not None:
            old, old_x, old_y, _ = previous
            if (old_y < 0 <= y and time-old <= .24
                    and (old_x*x <= 0 or min(abs(old_x), abs(x)) < .72)):
                return []
        previous = sample
        if trail:
            last, _, last_y, _ = trail[-1]
            if time-last > .14 or x*trail[0][1] <= 0 or abs(x) < .72 or y < last_y-.08:
                trail.clear()
        if trail or (-.26 <= y < 0 and abs(x) >= .72):
            trail.append(sample)
        if len(trail) >= 4 and y >= .65 and trail[-1][-1]["kind"] == "outside_rim_observation":
            return [row[-1] for row in trail]
    return []


def rebound_after_exit(shot, exit_end, balls, recovered, people, analytics_players):
    """Replay native ball control locally while retaining excluded people as blockers."""
    teams, frames = {}, []
    gaps = {row["frame_id"]: row for row in recovered}
    for row in balls:
        fid, time = row["frame_id"], row["timestamp_s"]
        if fid < exit_end["frame_id"]:
            continue
        if time-exit_end["timestamp_s"] > .75:
            break
        ball = row if row["accepted"] else gaps.get(fid)
        if ball is None:
            break
        u, v = ball["raw_u"], ball["raw_v"]
        observations = []
        for person in people.get(fid, ()):
            track, team = person["temp_track_id"], person["team"]
            player = analytics_players.get((fid, track))
            excluded = (team == "NONPLAYER" or player is None or player.get("possession_role_veto")
                        or player.get("reference_role_veto"))
            label = "referee" if excluded else "player"
            observations.append(Observation(row["clip_id"], fid, time, label, tuple(person["box"]),
                                            person["original_source"], temp_track_id=track))
            teams[fid, track] = team
        frame = Observation(row["clip_id"], fid, time, "basketball",
                            (max(0., u-2), max(0., v-2), u+2, v+2), "fallback")
        frames.append((observations, frame))

    flight = None
    for state, (_, frame) in zip(possessions(frames, {}), frames):
        fid = frame.frame_id
        if state["state"] == "UNASSIGNED":
            flight = dict(kind="observed_loose_ball", frame_id=fid, timestamp_s=frame.timestamp_s,
                          ball_u=sum(frame.bbox_xyxy[::2])/2, ball_v=sum(frame.bbox_xyxy[1::2])/2)
            continue
        if state["state"] == "PENDING":
            continue
        if state["state"] != "PLAYER_CONTROL" or flight is None:
            break
        track = state["controller"]
        team = teams[fid, track]
        if team not in ("A", "B"):
            break
        player = analytics_players[fid, track]
        receipt = dict(kind="observed_recovery", frame_id=fid, timestamp_s=frame.timestamp_s,
                       ball_u=sum(frame.bbox_xyxy[::2])/2, ball_v=sum(frame.bbox_xyxy[1::2])/2)
        outcome = None
        if shot["team"] in ("A", "B"):
            outcome = "OFFENSIVE" if team == shot["team"] else "DEFENSIVE"
        return dict(event_type="REBOUND", status="REVIEW", confidence=None, outcome=outcome,
                    timestamp_s=exit_end["timestamp_s"], end_timestamp_s=frame.timestamp_s,
                    start_frame_id=exit_end["frame_id"], end_frame_id=fid, team=team,
                    player_id=player["persistent_id"], recipient_id=None, points=None, temporary_track_id=track,
                    shot_start_frame_id=shot["start_frame_id"],
                    evidence=[exit_end, flight, *(_gap_evidence(row) for row in recovered if row["frame_id"] <= fid),
                              receipt])
    return None


def _gap_evidence(row):
    return dict(kind="rebound_foreground", frame_id=row["frame_id"], timestamp_s=row["timestamp_s"],
                ball_u=row["raw_u"], ball_v=row["raw_v"], before_frame_id=row["before_frame_id"],
                after_frame_id=row["after_frame_id"], foreground_score=row["foreground_score"])


def propose_rim_exits(video, events, camera, balls, players, frozen_roles, supplements):
    from adapters.rebound_foreground import recover_rebound_gaps

    geometry = {row["frame_id"]: row for row in camera}
    original = {row["frame_id"]: row for row in balls}
    supplemental = {row["frame_id"]: row for row in supplements}
    exits = {}
    existing_rebounds = {event["shot_start_frame_id"] for event in events if event["event_type"] == "REBOUND"}
    for event in events:
        if (event["event_type"] != "SHOT_ATTEMPT" or event["start_frame_id"] in existing_rebounds
                or (event["status"], event["outcome"]) not in (("REVIEW", "UNKNOWN"), ("CONFIRMED", "MISSED"))
                or not any(row["kind"] in ("near_rim", "rim_crossing") for row in event["evidence"])):
            continue
        proof = outside_exit(event, geometry, original, supplemental)
        if proof:
            exits[event["start_frame_id"]] = event, proof
    recovered, attempted = recover_rebound_gaps(video, geometry, original, [proof[-1] for _, proof in exits.values()])
    people = defaultdict(list)
    for row in frozen_roles:
        people[row["frame_id"]].append(row)
    analytics = {(row["frame_id"], row["temp_track_id"]): row for row in players}
    rebounds = []
    for shot, proof in exits.values():
        if shot["status"] == "REVIEW":
            shot.update(outcome="MISSED", confidence=None)
        shot["evidence"].extend(proof)
        exit_end = proof[-1]
        rebound = rebound_after_exit(shot, exit_end, balls, recovered.get(exit_end["frame_id"], ()), people, analytics)
        if rebound:
            rebounds.append(rebound)
    details = dict(searched_gaps=attempted, observations=recovered)
    summary = dict(outside_exits=len(exits), rebound_candidates=len(rebounds),
                   searched_gaps=attempted, recovered_centers=sum(map(len, recovered.values())))
    return rebounds, summary, details
