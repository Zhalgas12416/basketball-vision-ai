"""Export auditable basketball events and preliminary box scores from a saved timeline."""

import argparse
from collections import Counter
import csv
from math import isfinite
import json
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
    review = []
    for event in events:
        player, team = event["player_id"], event["team"]
        if event["status"] != "CONFIRMED" or not player or team is None:
            review.append(event["event_id"])
            continue
        keys = []
        stat = event["event_type"]
        if stat == "PASS":
            if not event["recipient_id"]:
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
        individual = players.setdefault((team, player), Counter())
        cumulative = teams.setdefault(team, Counter())
        individual.update(keys)
        cumulative.update(keys)
        if stat == "PASS":
            cumulative["passes_received"] += 1
        if stat == "SHOT_ATTEMPT" and event["outcome"] == "MADE" and event["points"] in (1, 2, 3):
            individual["points"] += event["points"]
            cumulative["points"] += event["points"]
    return dict(players=[dict(team=team, player_id=pid, **{k: tally[k] for k in BOX_FIELDS})
                         for (team, pid), tally in sorted(players.items())],
                teams=[dict(team=team, **{k: tally[k] for k in BOX_FIELDS}) for team, tally in sorted(teams.items())],
                review_event_ids=review)


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(analytics, output, hoop=None, oracle=None, video=None):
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
    events.sort(key=lambda e: (e["start_frame_id"], e["end_frame_id"]))
    for index, event in enumerate(events, 1):
        event.update(event_id=f"E{index:04d}", input_mode="oracle" if oracle else "automatic",
                     clip_id=observed[0]["clip_id"])
    scores = box_scores(events)
    summary = dict(input_mode="oracle" if oracle else "automatic", frames=len(observed),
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
    args = parser.parse_args()
    if args.hoop and (not all(map(isfinite, args.hoop)) or not (0 <= args.hoop[0] < args.hoop[2] and
                                                               0 <= args.hoop[1] < args.hoop[3])):
        parser.error("hoop requires ordered finite native pixel edges")
    print(json.dumps(run(args.analytics, args.out, args.hoop, args.oracle, args.video), indent=2))
