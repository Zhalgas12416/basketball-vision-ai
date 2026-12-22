"""Export auditable basketball events and preliminary box scores from a saved timeline."""

import argparse
from collections import Counter
import csv
from math import isfinite
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

from events.basketball_events import recognize_events, review_rim_approaches


STATE_LABELS = {
    "CONTESTED": "CONTESTED",
    "UNASSIGNED": "NO_CONTROL",
    "IN_FLIGHT": "NO_CONTROL",
    "EXCLUDED": "NO_CONTROL",
}
BOX_FIELDS = ("passes", "passes_received", "shot_attempts", "made", "missed", "points", "makes_without_point_value")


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
    review, unattributed = [], []
    for event in events:
        player, team = event["player_id"], event["team"]
        if event["status"] != "CONFIRMED" or team is None:
            review.append(event["event_id"])
            continue
        keys = []
        stat = event["event_type"]
        if stat == "PASS":
            if not player or not event["recipient_id"]:
                review.append(event["event_id"])
                continue
            keys.append("passes")
            received = players.setdefault((team, event["recipient_id"]), Counter())
            received["passes_received"] += 1
        elif stat == "SHOT_ATTEMPT":
            keys.append("shot_attempts")
            outcome = event["outcome"]
            if outcome in ("MADE", "MISSED"):
                keys.append(outcome.lower())
            if outcome == "MADE" and event["points"] is None:
                keys.append("makes_without_point_value")
        else:
            raise ValueError(f"Unknown event type {stat}")
        cumulative = teams.setdefault(team, Counter())
        individual = players.setdefault((team, player), Counter()) if player else None
        if individual is None:
            unattributed.append(event["event_id"])
        else:
            individual.update(keys)
        cumulative.update(keys)
        if stat == "PASS":
            cumulative["passes_received"] += 1
        if stat == "SHOT_ATTEMPT" and event["outcome"] == "MADE" and event["points"] in (1, 2, 3):
            if individual is not None:
                individual["points"] += event["points"]
            cumulative["points"] += event["points"]
    return dict(players=[dict(team=team, player_id=pid, **{k: tally[k] for k in BOX_FIELDS})
                         for (team, pid), tally in sorted(players.items())],
                teams=[dict(team=team, **{k: tally[k] for k in BOX_FIELDS}) for team, tally in sorted(teams.items())],
                review_event_ids=review, unattributed_event_ids=unattributed)


def apply_shot_reviews(events, rows, reviews):
    """Resolve explicit local visual reviews against native frames and a review candidate."""
    frames = {row["frame_id"]: row["timestamp_s"] for row in rows}
    used = set()
    for review in reviews:
        start, end = review["start_frame_id"], review["end_frame_id"]
        candidate = review["candidate_start_frame_id"]
        evidence = review["evidence_frames"]
        team, outcome = review["team"], review["outcome"]
        player = review.get("player_id")
        points = review.get("point_value")
        source = review["source"]
        matches = [e for e in events if e["event_type"] == "SHOT_ATTEMPT" and e["status"] == "REVIEW"
                   and e["start_frame_id"] == candidate]
        if len(matches) != 1 or candidate in used:
            raise ValueError("Review must identify exactly one unresolved shot candidate")
        event = matches[0]
        if (not {start, end, *evidence} <= frames.keys() or
                not start <= event["start_frame_id"] <= event["end_frame_id"] <= end or
                not {start, end} <= set(evidence) or any(not start <= f <= end for f in evidence)):
            raise ValueError("Review evidence must bracket the candidate on native frames")
        if (team not in ("A", "B") or outcome not in ("MADE", "MISSED") or
                not isinstance(source, str) or not source.strip() or
                (player is not None and not (isinstance(player, str)
                 and re.fullmatch(rf"{team}#[0-9]{{1,2}}(?:-[0-9]+)?", player))) or
                (points is not None and (type(points) is not int or points not in (1, 2, 3)
                                         or outcome != "MADE"))):
            raise ValueError("Invalid reviewed team, actor, outcome, point value or source")
        used.add(candidate)
        event.update(start_frame_id=start, end_frame_id=end, timestamp_s=frames[start],
                     end_timestamp_s=frames[end], player_id=player, team=team, status="CONFIRMED",
                     outcome=outcome, points=points, confidence=None, review_source=source,
                     candidate_start_frame_id=candidate)
        event["evidence"].extend(dict(kind="reviewed_native_frame", frame_id=f, timestamp_s=frames[f])
                                 for f in sorted(set(evidence)))


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(analytics, output, hoop=None, oracle=None, video=None, reviewed_events=None):
    timeline = pq.read_table(analytics/"timeline.parquet").to_pylist()
    players = pq.read_table(analytics/"players.parquet").to_pylist()
    balls = pq.read_table(analytics/"ball_trajectory.parquet").to_pylist()
    observed = possession_rows(timeline, players, balls)
    if not observed:
        raise ValueError("Empty analytics timeline")
    if oracle is not None:
        evidence = json.loads(oracle.read_text(encoding="utf-8"))
        aligned = {(r["frame_id"], r["timestamp_s"]) for r in observed}
        if len(evidence) != len(observed) or {(r["frame_id"], r["timestamp_s"]) for r in evidence} != aligned:
            raise ValueError("Oracle must align to every native frame and timestamp")
    else:
        evidence = observed
    events = list(recognize_events(evidence, hoop=hoop))
    events.extend(review_rim_approaches(evidence, hoop, events))
    if reviewed_events is not None:
        apply_shot_reviews(events, observed, json.loads(reviewed_events.read_text(encoding="utf-8-sig")))
    events.sort(key=lambda e: (e["start_frame_id"], e["end_frame_id"]))
    for index, event in enumerate(events, 1):
        event.update(event_id=f"E{index:04d}",
                     input_mode="reviewed" if "review_source" in event else "oracle" if oracle else "automatic",
                     clip_id=observed[0]["clip_id"])
    scores = box_scores(events)
    summary = dict(input_mode="oracle" if oracle else "automatic", frames=len(observed),
                   reviewed_events=sum(e["input_mode"] == "reviewed" for e in events),
                   possession_coverage=Counter(r["possession_status"] for r in observed),
                   event_status=Counter(e["status"] for e in events),
                   events=len(events), attributed_events=sum(e["player_id"] is not None for e in events),
                   ball_observed_frames=sum(r.get("ball_u") is not None for r in evidence),
                   confirmed_points=sum(r["points"] for r in scores["teams"]))
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (("events.json", events), ("box_score.json", scores), ("summary.json", summary)):
        (output/name).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    write_csv(output/"player_box_score.csv", scores["players"], ("team", "player_id", *BOX_FIELDS))
    write_csv(output/"team_box_score.csv", scores["teams"], ("team", *BOX_FIELDS))
    write_csv(output/"possession_uncertainty.csv", observed, tuple(observed[0]))
    if video:
        from visualization.timeline import render
        metrics = json.loads((analytics/"trajectory_metrics.json").read_text(encoding="utf-8"))
        frames = [dict(base, possession_status=row["possession_status"])
                  for base, row in zip(timeline, observed, strict=True)]
        render(video, output, frames, players, balls, metrics["calibration"]["reference"], {}, events=events)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analytics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hoop", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--oracle", type=Path, help="dense independent event evidence aligned to the analytics timeline")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--reviewed-events", type=Path, help="local visual adjudication of existing shot candidates")
    args = parser.parse_args()
    if args.hoop and (not all(map(isfinite, args.hoop)) or not (0 <= args.hoop[0] < args.hoop[2] and
                                                               0 <= args.hoop[1] < args.hoop[3])):
        parser.error("hoop requires ordered finite native pixel edges")
    print(json.dumps(run(args.analytics, args.out, args.hoop, args.oracle, args.video, args.reviewed_events), indent=2))
