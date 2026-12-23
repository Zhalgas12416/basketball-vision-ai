"""Export auditable basketball events and preliminary box scores from a saved timeline."""

import argparse
from collections import Counter
from hashlib import file_digest
import csv
from math import isfinite
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

from events.basketball_events import (
    POSSESSION_TRANSITIONS, possession_transitions, recognize_events, review_assists, review_rebounds,
    review_rim_approaches, review_sparse_rim_crossings, review_temporary_events,
)


STATE_LABELS = {
    "CONTESTED": "CONTESTED",
    "UNASSIGNED": "LOOSE_BALL",
    "IN_FLIGHT": "POSSIBLE_FLIGHT",
    "EXCLUDED": "EXCLUDED_NEAR_BALL",
}
BOX_FIELDS = ("passes", "passes_received", "shot_attempts", "made", "missed", "points", "makes_without_point_value")
SHOT_SPLITS = ("field_goals", "three_pointers", "free_throws")
CONTEXT_FIELDS = ("assists", "offensive_rebounds", "defensive_rebounds", "turnovers", "steals", "blocks")
SHOT_FIELDS = tuple(f"{kind}_{suffix}" for kind in SHOT_SPLITS for suffix in ("made", "attempted"))


def tally_fields(tally):
    result = {k: tally[k] for k in BOX_FIELDS}
    for kind in SHOT_SPLITS:
        attempted = f"{kind}_attempted"
        result[attempted] = tally.get(attempted)
        result[f"{kind}_made"] = tally[f"{kind}_made"] if attempted in tally else None
    result.update({k: tally.get(k) for k in CONTEXT_FIELDS})
    return result



def possession_rows(timeline, players, balls):
    by_key = {}
    for p in players:
        key = (p["clip_id"], p["frame_id"], p["player_id"])
        if key in by_key:
            raise ValueError(f"Duplicate analytics player {key}")
        by_key[key] = p
    rows = []
    for base, ball in zip(timeline, balls, strict=True):
        native = ("clip_id", "frame_id", "timestamp_s")
        if any(base[k] != ball[k] for k in native):
            raise ValueError("Ball and possession timelines differ")
        current = base["controller"]
        player = by_key.get((base["clip_id"], base["frame_id"], current))
        if current and player is None:
            raise ValueError("Controller is missing from the native player frame")
        identity = player["persistent_id"] if player else None
        if base["state"] == "PLAYER_CONTROL":
            if not current:
                raise ValueError("Control requires an observed player")
            status = "CONFIRMED_IDENTITY" if identity else "TEMPORARY_IDENTITY"
        else:
            status = STATE_LABELS.get(base["state"], "UNKNOWN")
        rows.append({**{k: base[k] for k in native}, "state": base["state"], "possession_status": status,
                     "controller": identity if status == "CONFIRMED_IDENTITY" else None,
                     "controller_team": player["team"] if player else None,
                     "temporary_track_id": player["temp_track_id"] if player else None,
                     "ball_u": ball["raw_u"] if ball["accepted"] else None,
                     "ball_v": ball["raw_v"] if ball["accepted"] else None})
    return rows


def box_scores(events):
    players, teams = {}, {}
    review, unattributed, contributions = [], [], []
    seen = set()

    def credit(event_id, team, player, stat, value=1):
        contributions.append(dict(event_id=event_id, team=team, player_id=player, stat=stat, value=value))
        tally = teams.setdefault(team, Counter()) if player is None else players.setdefault((team, player), Counter())
        tally[stat] += value

    for event in events:
        event_id = event["event_id"]
        if not event_id or event_id in seen:
            raise ValueError("Box scores require unique, nonempty event IDs")
        seen.add(event_id)
        player, team = event["player_id"], event["team"]
        if event["status"] == "REJECTED":
            continue
        if event["status"] != "CONFIRMED" or team is None:
            review.append(event_id)
            continue
        stat = event["event_type"]
        if stat == "PASS":
            recipient = event["recipient_id"]
            if not player or not recipient:
                if not event.get("review_source"):
                    review.append(event_id)
                    continue
                unattributed.append(event_id)
            if player is not None and recipient == player:
                raise ValueError("A pass requires distinct player identities")
            for actor, field in ((player, "passes"), (recipient, "passes_received")):
                if actor is not None:
                    credit(event_id, team, actor, field)
                credit(event_id, team, None, field)
        elif stat == "SHOT_ATTEMPT":
            outcome, points = event["outcome"], event["points"]
            if (outcome not in ("MADE", "MISSED", "UNKNOWN") or
                    (points is not None and (outcome != "MADE" or type(points) is not int or points not in (1, 2, 3)))):
                raise ValueError("Inconsistent shot outcome or point value")
            fields = [("shot_attempts", 1)]
            if outcome in ("MADE", "MISSED"):
                fields.append((outcome.lower(), 1))
            if outcome == "MADE":
                fields.append(("makes_without_point_value", 1) if points is None else ("points", points))
            value = event.get("shot_value", points)
            if value is not None:
                if type(value) is not int or value not in (1, 2, 3) or (points is not None and points != value):
                    raise ValueError("Inconsistent shot classification")
                categories = {1: ("free_throws",), 2: ("field_goals",),
                              3: ("field_goals", "three_pointers")}[value]
                for category in categories:
                    fields.append((f"{category}_attempted", 1))
                    if outcome == "MADE":
                        fields.append((f"{category}_made", 1))
            if event.get("blocker_id"):
                defender = event["blocker_id"]
                opponent = "B" if team == "A" else "A"
                if (team not in ("A", "B") or outcome != "MISSED" or not event.get("review_source")
                        or not re.fullmatch(rf"{opponent}#[0-9]{{1,2}}(?:-[0-9]+)?", defender)
                        or not any(item["kind"] == "reviewed_block_contact" for item in event["evidence"])):
                    raise ValueError("Block credit requires reviewed contact by an identified opponent")
                credit(event_id, opponent, None, "blocks")
                credit(event_id, opponent, defender, "blocks")
            if player is None:
                unattributed.append(event_id)
            for field, value in fields:
                credit(event_id, team, None, field, value)
                if player is not None:
                    credit(event_id, team, player, field, value)
        elif stat in POSSESSION_TRANSITIONS:
            continue
        elif stat == "TURNOVER":
            if not player or not event.get("review_source"):
                raise ValueError("Turnovers require reviewed attribution")
            credit(event_id, team, None, "turnovers")
            credit(event_id, team, player, "turnovers")
            if event.get("credit_steal"):
                recipient, opponent = event["recipient_id"], event["recipient_team"]
                if not recipient or {team, opponent} != {"A", "B"}:
                    raise ValueError("A steal requires an identified opponent")
                credit(event_id, opponent, None, "steals")
                credit(event_id, opponent, recipient, "steals")
        elif stat in ("ASSIST", "REBOUND"):
            field = "assists" if stat == "ASSIST" else {
                "OFFENSIVE": "offensive_rebounds", "DEFENSIVE": "defensive_rebounds"
            }.get(event["outcome"])
            if not field or not player or not event.get("review_source"):
                raise ValueError("Context statistics require reviewed attribution")
            credit(event_id, team, None, field)
            credit(event_id, team, player, field)
        else:
            raise ValueError(f"Unknown event type {stat}")
    return dict(players=[dict(team=team, player_id=pid, **tally_fields(tally))
                         for (team, pid), tally in sorted(players.items())],
                teams=[dict(team=team, **tally_fields(tally)) for team, tally in sorted(teams.items())],
                review_event_ids=review, unattributed_event_ids=unattributed,
                contributions=contributions,
                unavailable_statistics={})


def apply_shot_reviews(events, rows, reviews):
    """Confirm local visual reviews with native evidence, with or without a candidate."""
    frames = {row["frame_id"]: row["timestamp_s"] for row in rows}
    used = set()
    for review in reviews:
        start, end = review["start_frame_id"], review["end_frame_id"]
        candidate = review["candidate_start_frame_id"]
        evidence = review["evidence_frames"]
        team, outcome = review["team"], review["outcome"]
        player = review.get("player_id")
        points = review.get("point_value")
        shot_value = review.get("shot_value", points)
        source = review["source"]
        if (type(start) is not int or type(end) is not int or start >= end
                or any(type(frame) is not int for frame in evidence)
                or not {start, end, *evidence} <= frames.keys() or not {start, end} <= set(evidence)
                or any(not start <= frame <= end for frame in evidence)):
            raise ValueError("Review evidence must bracket the shot on native frames")
        if candidate is None:
            if len(set(evidence)) < 3 or any(e["event_type"] == "SHOT_ATTEMPT" and e["status"] != "REJECTED"
                                             and e["start_frame_id"] <= end and e["end_frame_id"] >= start
                                             for e in events):
                raise ValueError("New reviewed shots require internal evidence and no overlapping shot")
            event = dict(event_type="SHOT_ATTEMPT", recipient_id=None, evidence=[])
        else:
            matches = [e for e in events if e["event_type"] == "SHOT_ATTEMPT" and e["status"] == "REVIEW"
                       and e["start_frame_id"] == candidate]
            if len(matches) != 1 or candidate in used:
                raise ValueError("Review must identify exactly one unresolved shot candidate")
            event = matches[0]
            if not start <= event["start_frame_id"] <= event["end_frame_id"] <= end:
                raise ValueError("Review evidence must bracket the candidate on native frames")
        if (team not in ("A", "B") or outcome not in ("MADE", "MISSED") or
                not isinstance(source, str) or not source.strip() or
                (player is not None and not (isinstance(player, str)
                 and re.fullmatch(rf"{team}#[0-9]{{1,2}}(?:-[0-9]+)?", player))) or
                (points is not None and (type(points) is not int or points not in (1, 2, 3)
                                         or outcome != "MADE"))):
            raise ValueError("Invalid reviewed team, actor, outcome, point value or source")
        if shot_value is not None and (type(shot_value) is not int or shot_value not in (1, 2, 3)
                                       or (points is not None and points != shot_value)):
            raise ValueError("Invalid reviewed shot classification")
        blocker, contact = review.get("blocker_id"), review.get("block_frame_id")
        if blocker is not None or contact is not None:
            opponent = "B" if team == "A" else "A"
            if (outcome != "MISSED" or not isinstance(blocker, str)
                    or not re.fullmatch(rf"{opponent}#[0-9]{{1,2}}(?:-[0-9]+)?", blocker)
                    or type(contact) is not int or contact not in evidence):
                raise ValueError("Block review requires an opponent and a native contact frame")
            event["blocker_id"] = blocker
            event["evidence"].append(dict(kind="reviewed_block_contact", frame_id=contact,
                                          timestamp_s=frames[contact]))
        if candidate is None:
            events.append(event)
        else:
            used.add(candidate)
        event.update(start_frame_id=start, end_frame_id=end, timestamp_s=frames[start],
                     end_timestamp_s=frames[end], player_id=player, team=team, status="CONFIRMED",
                     outcome=outcome, points=points, shot_value=shot_value, confidence=None, review_source=source,
                     candidate_start_frame_id=candidate)
        event["evidence"].extend(dict(kind="reviewed_native_frame", frame_id=f, timestamp_s=frames[f])
                                 for f in sorted(set(evidence)))


def missed_pass_reviews(events, rows, reviews):
    """Add independently reviewed same-team transfers without inventing an actor."""
    native = {row["frame_id"]: row["timestamp_s"] for row in rows}
    for review in reviews:
        start, end = review["start_frame_id"], review["end_frame_id"]
        evidence = review["evidence_frames"]
        if (type(start) is not int or type(end) is not int or start >= end
                or any(type(frame) is not int for frame in evidence)
                or not {start, end, *evidence} <= native.keys() or not {start, end} <= set(evidence)
                or len(set(evidence)) < 3 or any(not start <= frame <= end for frame in evidence)):
            raise ValueError("A reviewed pass requires native release, flight, and receipt evidence")
        if any(event["event_type"] in ("PASS", "SHOT_ATTEMPT") and event["status"] != "REJECTED"
               and event["start_frame_id"] < end and event["end_frame_id"] > start for event in events):
            raise ValueError("A missed pass review cannot overlap an existing pass or shot")
        team, source = review["team"], review["source"]
        sender, recipient = review.get("player_id"), review.get("recipient_id")
        if (team not in ("A", "B") or not isinstance(source, str) or not source.strip()
                or (sender is not None and sender == recipient)
                or any(value is not None and (not isinstance(value, str)
                       or not re.fullmatch(rf"{team}#[0-9]{{1,2}}(?:-[0-9]+)?", value))
                       for value in (sender, recipient))):
            raise ValueError("Invalid reviewed pass team, actors or source")
        yield dict(event_type="PASS", status="CONFIRMED", confidence=None, outcome=None, points=None,
                   team=team, player_id=sender, recipient_id=recipient, review_source=source,
                   start_frame_id=start, end_frame_id=end, timestamp_s=native[start], end_timestamp_s=native[end],
                   evidence=[dict(kind="reviewed_native_frame", frame_id=frame, timestamp_s=native[frame])
                             for frame in sorted(set(evidence))])


def apply_context_reviews(events, rows, reviews):
    """Confirm or reject a generated candidate while retaining its native evidence."""
    native = {row["frame_id"]: row["timestamp_s"] for row in rows}
    indexed = {event["event_id"]: event for event in events}
    for review in reviews:
        event = indexed.get(review["event_id"])
        frames = set(review["evidence_frames"])
        source, decision = review["source"], review["decision"]
        if (event is None or event["event_type"] != review["event_type"]
                or event["event_type"] not in ("ASSIST", "REBOUND", "TURNOVER") or event["status"] != "REVIEW"):
            raise ValueError("Context review must identify an unresolved candidate")
        start, end = event["start_frame_id"], event["end_frame_id"]
        if (not {start, end} <= frames or any(f not in native or not start <= f <= end for f in frames)
                or not isinstance(source, str) or not source.strip() or decision not in ("CONFIRMED", "REJECTED")):
            raise ValueError("Invalid context decision or native evidence")
        if decision == "CONFIRMED" and not event["player_id"]:
            raise ValueError("Confirming a context statistic requires a resolved player")
        steal = review.get("credit_steal", False)
        if not isinstance(steal, bool) or (steal and (
                event["event_type"] != "TURNOVER" or decision != "CONFIRMED" or not event["recipient_id"])):
            raise ValueError("Steal credit requires an explicitly confirmed turnover")
        event.update(status=decision, confidence=None, review_source=source, input_mode="reviewed")
        if event["event_type"] == "TURNOVER":
            event["credit_steal"] = steal
        event["evidence"].extend(dict(kind="reviewed_native_frame", frame_id=f, timestamp_s=native[f])
                                 for f in sorted(frames))


def evidence_playback(event, origin):
    """Locate an event and its supporting observations on the annotated clip."""
    times = [event["timestamp_s"], event["end_timestamp_s"]]
    times.extend(row["timestamp_s"] for row in event["evidence"])
    return dict(start_s=round(min(times) - origin, 9), end_s=round(max(times) - origin, 9))


def review_queue(events, scores, video_start_s):
    """Create a local review index with offsets into the exported clip."""
    pending = set(scores["review_event_ids"])
    unattributed = set(scores["unattributed_event_ids"])
    items = []
    for event in events:
        event_id = event["event_id"]
        if event_id not in pending and event_id not in unattributed:
            continue
        reason = ("candidate" if event["status"] == "REVIEW" else
                  "player_unattributed" if event_id in unattributed else "incomplete_attribution")
        items.append(dict(
            event_id=event_id, event_type=event["event_type"], reason=reason,
            start_frame_id=event["start_frame_id"], end_frame_id=event["end_frame_id"],
            timestamp_s=event["timestamp_s"], end_timestamp_s=event["end_timestamp_s"],
            clip_start_s=round(event["timestamp_s"] - video_start_s, 9),
            clip_end_s=round(event["end_timestamp_s"] - video_start_s, 9),
            player_id=event["player_id"], team=event["team"], outcome=event["outcome"],
            linked_event_ids=[event[key] for key in ("shot_event_id", "pass_event_id") if key in event],
            evidence=event["evidence"],
            **{key: event[key] for key in ("sender_track_id", "recipient_track_id", "shooter_track_id",
                                          "shooter_candidate_id") if key in event},
            **({"temporary_track_id": event["temporary_track_id"]}
               if event["event_type"] == "REBOUND" and any(row["kind"].startswith("outside_rim_")
                                                          for row in event["evidence"]) else {}),
        ))
    return sorted(items, key=lambda item: (item["start_frame_id"], item["event_id"]))


def review_provenance(events, scores):
    """Separate status and credited team statistics by event provenance."""
    modes = {event["event_id"]: event["input_mode"] for event in events}
    by_mode = {}
    for event in events:
        mode = event["input_mode"]
        by_mode.setdefault(mode, dict(event_status=Counter(), team_stat_credit=Counter()))
        by_mode[mode]["event_status"][event["status"]] += 1
    for row in scores["contributions"]:
        if row["player_id"] is None:
            by_mode[modes[row["event_id"]]]["team_stat_credit"][row["stat"]] += row["value"]
    return by_mode


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def shot_candidates(evidence, hoop, events, temporary, sparse_rim_review):
    shots = [event for event in events if event["event_type"] == "SHOT_ATTEMPT"]
    events.extend(event for event in temporary if event["event_type"] == "SHOT_ATTEMPT"
                  and not any(shot["start_frame_id"] <= event["end_frame_id"]
                              and shot["end_frame_id"] >= event["start_frame_id"] for shot in shots))
    events.extend(review_rim_approaches(evidence, hoop, events))
    if sparse_rim_review:
        events.extend(review_sparse_rim_crossings(evidence, hoop, events))


def foreground_shot_candidates(video, camera, balls, observed, events, *, backfill=False, lateral=False):
    """Request native foreground evidence for shots without changing possession or passes."""
    import numpy as np

    from adapters.rim_foreground import recover
    from geometry.moving_camera import rim_segments

    geometry, anchor_rims = camera
    points = np.asarray([(row["raw_u"], row["raw_v"]) for row in balls], dtype=float)
    requests, recovered = recover(video, geometry, points, [row["accepted"] for row in balls],
                                  backfill=backfill, lateral=lateral)
    backward_frames = {observed[index]["frame_id"] for gap in requests if gap.one_sided for index in gap.missing()}
    rows = list(observed)
    additions = {}
    for index, hit in recovered.items():
        row = observed[index]
        if row["state"] != "MISSING" or row["ball_u"] is not None:
            continue
        rows[index] = dict(row, ball_u=hit.u, ball_v=hit.v, state="UNASSIGNED", ball_source="rim_foreground")
        additions[row["frame_id"]] = dict(kind="rim_foreground", frame_id=row["frame_id"],
                                           timestamp_s=row["timestamp_s"], ball_u=hit.u, ball_v=hit.v,
                                           foreground_score=hit.foreground_score)
    for segment, rim in rim_segments(rows, geometry, anchor_rims, bridge_missing_frame=True):
        candidates = list(review_rim_approaches(segment, rim, events))
        candidates.extend(review_sparse_rim_crossings(segment, rim, [*events, *candidates],
                                                       include_recovered=True))
        for event in candidates:
            start, end = event["start_frame_id"], event["end_frame_id"]
            support = [row for frame, row in additions.items() if start <= frame <= end]
            if any(row["frame_id"] in backward_frames for row in support):
                proof = {item["kind"]: item["frame_id"] for item in event["evidence"]}
                if (proof.get("last_observed_above_rim") not in backward_frames
                        or "below_rim_descent" not in proof or proof["below_rim_descent"] in additions):
                    continue
            if not support or any(other["event_type"] in ("SHOT_ATTEMPT", "PASS")
                                  and other["start_frame_id"] <= end and other["end_frame_id"] >= start
                                  for other in events):
                continue
            event["evidence"].extend(support)
            events.append(event)
    return dict(
        requests=[dict(reason=("observed_lateral_exit" if gap.lateral else
                               "observed_below_rim_descent" if gap.one_sided else "observed_rim_bracket"),
                       before_frame_id=observed[gap.before]["frame_id"],
                       after_frame_id=observed[gap.after]["frame_id"]) for gap in requests],
        observations=list(additions.values()),
    )


def run(analytics, output, hoop=None, oracle=None, video=None, reviewed_events=None, *, sparse_rim_review=False,
        camera=None, rim_foreground_video=None, scoreboard=None, rim_backfill=False, shot_attribution_blue_team=None,
        shot_attribution_dark_zero_team=None,
        shot_launch_recovery=False, outside_rim_perception=None, rebound_attribution_blue_team=None,
        rim_lateral_recovery=False):
    timeline = pq.read_table(analytics/"timeline.parquet").to_pylist()
    players = pq.read_table(analytics/"players.parquet").to_pylist()
    balls = pq.read_table(analytics/"ball_trajectory.parquet").to_pylist()
    observed = possession_rows(timeline, players, balls)
    if not observed:
        raise ValueError("Empty analytics timeline")
    if rim_foreground_video is not None and (camera is None or not sparse_rim_review or oracle is not None):
        raise ValueError("Rim foreground recovery requires moving-camera sparse review and automatic evidence")
    if rim_backfill and rim_foreground_video is None:
        raise ValueError("Rim backfill requires foreground recovery")
    if rim_lateral_recovery and rim_foreground_video is None:
        raise ValueError("Lateral rim recovery requires foreground recovery")
    if outside_rim_perception is not None and (camera is None or rim_foreground_video is None):
        raise ValueError("Outside-rim review requires moving-camera foreground recovery")
    if rebound_attribution_blue_team is not None and (outside_rim_perception is None
                                                       or rebound_attribution_blue_team not in ("A", "B")):
        raise ValueError("Rebound jersey attribution requires outside-rim review and a configured blue-print team")
    if scoreboard is not None and oracle is not None:
        raise ValueError("Scoreboard corroboration requires automatic shot evidence")
    jersey_teams = [team for team in (shot_attribution_blue_team, shot_attribution_dark_zero_team) if team is not None]
    if jersey_teams and (scoreboard is None or any(team not in ("A", "B") for team in jersey_teams)
                         or len(set(jersey_teams)) != len(jersey_teams)):
        raise ValueError("Shot attribution requires a scoreboard and distinct configured jersey teams")
    if shot_launch_recovery and (camera is None or not jersey_teams):
        raise ValueError("Shot launch recovery requires moving-camera geometry and shot attribution")
    if camera is not None:
        if hoop is not None:
            raise ValueError("Choose either a fixed hoop or moving-camera geometry")
        if len(camera[0]) != len(observed) or any(
            a["frame_id"] != b["frame_id"] or abs(a["timestamp_s"] - b["timestamp_s"]) > 1e-6
            for a,b in zip(camera[0], observed)
        ):
            raise ValueError("Camera geometry must match the native analytics timeline")
    if oracle is not None:
        evidence = json.loads(oracle.read_text(encoding="utf-8"))
        aligned = {(r["frame_id"], r["timestamp_s"]) for r in observed}
        if len(evidence) != len(observed) or {(r["frame_id"], r["timestamp_s"]) for r in evidence} != aligned:
            raise ValueError("Oracle must align to every native frame and timestamp")
    else:
        evidence = observed
    events = list(recognize_events(evidence, hoop=hoop))
    temporary = list(review_temporary_events(evidence, hoop))
    if camera is None:
        shot_candidates(evidence, hoop, events, temporary, sparse_rim_review)
    else:
        from geometry.moving_camera import rim_segments
        for segment, rim in rim_segments(evidence, *camera, bridge_missing_frame=sparse_rim_review):
            segment_events = list(recognize_events(segment, hoop=rim))
            shot_candidates(segment, rim, segment_events, review_temporary_events(segment, rim), sparse_rim_review)
            for event in segment_events:
                if event["event_type"] == "SHOT_ATTEMPT" and not any(
                        other["event_type"] == "PASS" and other["start_frame_id"] <= event["end_frame_id"]
                        and other["end_frame_id"] >= event["start_frame_id"] for other in events):
                    # Camera registration supports a review hypothesis only.
                    event.update(status="REVIEW", points=None)
                    events.append(event)
    foreground = None
    if rim_foreground_video is not None:
        foreground = foreground_shot_candidates(rim_foreground_video, camera, balls, observed, events,
                                                 backfill=rim_backfill, lateral=rim_lateral_recovery)
    reviews = json.loads(reviewed_events.read_text(encoding="utf-8-sig")) if reviewed_events else []
    apply_shot_reviews(events, observed, [r for r in reviews if r.get("event_type", "SHOT_ATTEMPT") == "SHOT_ATTEMPT"])
    scoreboard_export = None
    shot_attribution = None
    recovered_launches = {}
    if scoreboard is not None:
        from adapters.scoreboard import read_scoreboard
        from events.scoreboard_scoring import corroborate_shots

        score_video, profile = scoreboard
        scoreboard_export = read_scoreboard(score_video, observed, json.loads(profile.read_text(encoding="utf-8-sig")))
        corroborate_shots(events, scoreboard_export["updates"])
        if jersey_teams:
            from events.shot_attribution import attribute_scoreboard_shots

            shot_attribution, recovered_launches = attribute_scoreboard_shots(
                events, balls, players, score_video, shot_attribution_blue_team,
                dark_zero_team=shot_attribution_dark_zero_team,
                launch_camera=camera[0] if shot_launch_recovery else None)
    events.extend(review_rebounds(evidence, events))
    events.sort(key=lambda e: (e["start_frame_id"], e["end_frame_id"]))
    for index, event in enumerate(events, 1):
        event.update(event_id=f"E{index:04d}",
                     input_mode="reviewed" if "review_source" in event else "oracle" if oracle else "automatic",
                     clip_id=observed[0]["clip_id"])
    shots = {e["start_frame_id"]: e["event_id"] for e in events if e["event_type"] == "SHOT_ATTEMPT"}
    for event in events:
        if event["event_type"] == "REBOUND":
            event["shot_event_id"] = shots[event["shot_start_frame_id"]]
    assists = list(review_assists(evidence, events))
    for index, event in enumerate(assists, len(events) + 1):
        event.update(event_id=f"E{index:04d}", input_mode="oracle" if oracle else "automatic",
                     clip_id=observed[0]["clip_id"])
    events.extend(assists)
    for index, event in enumerate(possession_transitions(evidence), len(events) + 1):
        event.update(event_id=f"E{index:04d}", input_mode="oracle" if oracle else "automatic",
                     clip_id=observed[0]["clip_id"])
        events.append(event)
    passes = (event for event in temporary if event["event_type"] == "PASS")
    for index, event in enumerate(passes, len(events) + 1):
        event.update(event_id=f"E{index:04d}", input_mode="oracle" if oracle else "automatic",
                     clip_id=observed[0]["clip_id"])
        events.append(event)
    pass_reviews = [r for r in reviews if r.get("event_type") == "PASS"]
    for index, event in enumerate(missed_pass_reviews(events, observed, pass_reviews), len(events) + 1):
        event.update(event_id=f"E{index:04d}", input_mode="reviewed", clip_id=observed[0]["clip_id"])
        events.append(event)
    outside_summary = None
    if outside_rim_perception is not None:
        from events.rim_exit import propose_rim_exits

        roles = pq.read_table(outside_rim_perception/"team_timeline.parquet").to_pylist()
        native = {row["frame_id"]: row["timestamp_s"] for row in observed}
        if (not roles or any(native.get(row["frame_id"]) != row["timestamp_s"] for row in roles)):
            raise ValueError("Outside-rim review roles must match the native perception timeline")
        expected = {(p["frame_id"], p["temp_track_id"]): p["team"]
                    for p in roles if p["team"] != "NONPLAYER"}
        actual = {(p["frame_id"], p["temp_track_id"]): p["team"] for p in players}
        if actual != {key: team if team in ("A", "B") else None for key, team in expected.items()}:
            raise ValueError("Outside-rim review roles differ from the analytics policy")
        rebounds, outside_summary, outside_details = propose_rim_exits(
            rim_foreground_video, events, camera[0], balls, players, roles, foreground["observations"])
        if rebound_attribution_blue_team is not None:
            from events.rebound_identity import attribute_rebound_jerseys

            unresolved = [rebound for rebound in rebounds if rebound["player_id"] is None]
            sampled = attribute_rebound_jerseys(rim_foreground_video, unresolved, players,
                                                 rebound_attribution_blue_team)
            outside_details["rebound_blue_team"] = rebound_attribution_blue_team
            outside_summary["rebound_jersey_sampled_crops"] = sampled
            outside_summary["rebound_jersey_attributed"] = sum(r["player_id"] is not None for r in unresolved)
        for index, event in enumerate(rebounds, len(events)+1):
            event.update(event_id=f"E{index:04d}", input_mode="automatic", clip_id=observed[0]["clip_id"],
                         shot_event_id=shots[event["shot_start_frame_id"]])
            events.append(event)
    apply_context_reviews(events, observed, [r for r in reviews if r.get("event_type", "SHOT_ATTEMPT") not in ("PASS", "SHOT_ATTEMPT")])
    events.sort(key=lambda e: (e["start_frame_id"], e["end_frame_id"]))
    origin = observed[0]["timestamp_s"]
    for event in events:
        event["evidence_playback"] = evidence_playback(event, origin)
    scores = box_scores(events)
    queue = review_queue(events, scores, origin)
    summary = dict(review_queue_items=len(queue), input_mode="oracle" if oracle else "automatic", frames=len(observed),
                   reviewed_events=sum(e["input_mode"] == "reviewed" for e in events),
                   possession_coverage=Counter(r["possession_status"] for r in observed),
                   event_status=Counter(e["status"] for e in events),
                   events=len(events), attributed_events=sum(e["player_id"] is not None for e in events),
                   ball_observed_frames=sum(r.get("ball_u") is not None for r in evidence),
                   confirmed_points=sum(r["points"] for r in scores["teams"]))
    if summary["reviewed_events"]:
        summary["input_mode"] += "_with_review"
        summary["by_event_input_mode"] = review_provenance(events, scores)
    if sparse_rim_review:
        summary["sparse_rim_review"] = True
    if foreground is not None:
        summary["rim_foreground"] = {key: len(rows) for key, rows in foreground.items()}
    if rim_lateral_recovery:
        summary["rim_lateral_recovery"] = True
    if scoreboard_export is not None:
        summary["scoreboard"] = dict(readings=len(scoreboard_export["readings"]),
                                     updates=len(scoreboard_export["updates"]),
                                     corroborated=sum(any(row["kind"] == "scoreboard_increase" for row in event["evidence"])
                                                      for event in events))
    if shot_attribution is not None:
        summary["shot_attribution"] = shot_attribution
    if shot_launch_recovery:
        summary["shot_launch_recovery"] = dict(requests=len(recovered_launches),
                                               observations=sum(map(len,recovered_launches.values())))
    if outside_summary is not None:
        summary["outside_rim_review"] = outside_summary
    output.mkdir(parents=True, exist_ok=False)
    if foreground is not None:
        (output/"rim_foreground.json").write_text(json.dumps(foreground, indent=2)+"\n", encoding="utf-8")
    if scoreboard_export is not None:
        (output/"scoreboard.json").write_text(json.dumps(scoreboard_export, indent=2)+"\n", encoding="utf-8")
    if shot_launch_recovery:
        (output/"shot_launch_recovery.json").write_text(
            json.dumps(recovered_launches, indent=2)+"\n", encoding="utf-8")
    if outside_summary is not None:
        (output/"outside_rim_review.json").write_text(
            json.dumps(outside_details, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for name, value in (("events.json", events), ("box_score.json", scores), ("review_queue.json", queue), ("summary.json", summary)):
        (output/name).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    write_csv(output/"player_box_score.csv", scores["players"], ("team", "player_id", *BOX_FIELDS, *SHOT_FIELDS, *CONTEXT_FIELDS))
    write_csv(output/"team_box_score.csv", scores["teams"], ("team", *BOX_FIELDS, *SHOT_FIELDS, *CONTEXT_FIELDS))
    write_csv(output/"possession_uncertainty.csv", observed, tuple(observed[0]))
    if video:
        from visualization.timeline import render
        metrics = json.loads((analytics/"trajectory_metrics.json").read_text(encoding="utf-8"))
        frames = [dict(base, possession_status=row["possession_status"])
                  for base, row in zip(timeline, observed, strict=True)]
        if camera is not None:
            for frame, geometry in zip(frames, camera[0], strict=True):
                frame["moving_rim"] = geometry["rim"]
        render(video, output, frames, players, balls, metrics["calibration"]["reference"], {}, events=events)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analytics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hoop", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--oracle", type=Path, help="dense independent event evidence aligned to the analytics timeline")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--reviewed-events", type=Path, help="local native-frame reviews of candidates and missed events")
    parser.add_argument("--sparse-rim-review", action="store_true",
                        help="queue observed rim crossings separated by a brief evidence gap")
    parser.add_argument("--moving-camera", action="store_true",
                        help="replay the saved camera_geometry.parquet alongside the analytics")
    parser.add_argument("--rim-foreground-video", type=Path,
                        help="opt in to recovering native foreground evidence around the moving rim")
    parser.add_argument("--rim-backfill", action="store_true",
                        help="look backward from an observed descent below the rim")
    parser.add_argument("--rim-lateral-recovery", action="store_true",
                        help="search native frames bracketed by an approach and an outside-rim descent")
    parser.add_argument("--scoreboard", type=Path, nargs=2, metavar=("VIDEO", "PROFILE"),
                        help="opt in to corroborating shot candidates with a configured scoreboard")
    parser.add_argument("--shot-attribution-blue-team", choices=("A", "B"),
                        help="use release and jersey evidence when this team wears light jerseys with blue digits")
    parser.add_argument("--shot-attribution-dark-zero-team", choices=("A", "B"),
                        help="look for an isolated bright jersey 0 on this dark-kit team")
    parser.add_argument("--shot-launch-recovery", action="store_true",
                        help="search native frames just before the first observed shot flight")
    parser.add_argument("--outside-rim-review-perception", type=Path,
                        help="propose misses and rebounds with the frozen role perception cache")
    parser.add_argument("--rebound-attribution-blue-team", choices=("A", "B"),
                        help="read jerseys on continuous rebound tracks for the light kit with blue digits")
    args = parser.parse_args()
    if args.scoreboard and not args.moving_camera:
        parser.error("scoreboard replay requires saved moving-camera geometry to verify the source")
    if args.hoop and (not all(map(isfinite, args.hoop)) or not (0 <= args.hoop[0] < args.hoop[2] and
                                                               0 <= args.hoop[1] < args.hoop[3])):
        parser.error("hoop requires ordered finite native pixel edges")
    camera = None
    if args.moving_camera:
        if args.hoop is not None:
            parser.error("moving-camera replay uses saved rim geometry")
        table = pq.read_table(args.analytics/"camera_geometry.parquet")
        metadata = table.schema.metadata or {}
        if b"anchor_rims" not in metadata or b"video_sha256" not in metadata:
            parser.error("camera geometry is missing its source or rim metadata")
        score_video = args.scoreboard[0] if args.scoreboard else None
        if args.outside_rim_review_perception is not None:
            cache = json.loads((args.outside_rim_review_perception/"summary.json").read_text(encoding="utf-8"))
            if cache.get("video_sha256", "").encode() != metadata[b"video_sha256"]:
                parser.error("outside-rim review perception differs from the saved camera source")
        for source in {args.video, args.rim_foreground_video, score_video} - {None}:
            with source.open("rb") as file:
                if file_digest(file, "sha256").hexdigest().encode() != metadata[b"video_sha256"]:
                    parser.error("video differs from the saved camera source")
        camera = table.to_pylist(), json.loads(metadata[b"anchor_rims"])
    print(json.dumps(run(args.analytics, args.out, args.hoop, args.oracle, args.video, args.reviewed_events,
                         sparse_rim_review=args.sparse_rim_review, camera=camera,
                         rim_foreground_video=args.rim_foreground_video, scoreboard=args.scoreboard,
                         rim_backfill=args.rim_backfill, shot_attribution_blue_team=args.shot_attribution_blue_team,
                         shot_attribution_dark_zero_team=args.shot_attribution_dark_zero_team,
                         shot_launch_recovery=args.shot_launch_recovery,
                         outside_rim_perception=args.outside_rim_review_perception,
                         rebound_attribution_blue_team=args.rebound_attribution_blue_team,
                         rim_lateral_recovery=args.rim_lateral_recovery), indent=2))
