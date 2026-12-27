"""Synthetic, offline evidence stress test. Never pass the event references to the runner."""

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from evaluation.event_replay import evaluate
from scripts.basketball_run import possession_rows, run

RIM = (90, 38, 110, 42)
A, B, C = "A#1", "A#2", "B#3"
TRANSFER = [(10, 68, A), (25, 66, None), (40, 66, None), (55, 68, B)]
SHOT = [(55, 68, B), (80, 31, None), (93, 20, None), (99, 35, None), (101, 49, None)]
SCENES = {
    "pass": TRANSFER,
    "made": SHOT,
    "unverified": SHOT,
    "miss": SHOT[:3]
    + [(118, 35, None), (123, 48, None), (130, 56, None), (134, 66, C)],
    "assist": TRANSFER + SHOT,
    "opponent": TRANSFER[:3] + [(55, 68, C)],
    "contested": [(40, 65, A), (80, 59, None), (120, 59, "?"), (156, 65, B)],
}
# Separate synthetic hand annotations, limited to outcome/value at release.
ANNOTATIONS = {
    "made": (0, "MADE", 2),
    "assist": (4, "MADE", 2),
    "miss": (0, "MISSED", None),
}
KINDS = ["PASS", "SHOT_ATTEMPT", "TURNOVER", "ASSIST", "REBOUND"]


def reference(name):
    labels = []

    def add(
        kind,
        start,
        end,
        actor,
        recipient=None,
        outcome=None,
        points=None,
        status="CONFIRMED",
    ):
        labels.append(
            {
                "event_id": f"R{len(labels)}",
                "event_type": kind,
                "start_frame_id": start,
                "end_frame_id": end,
                "player_id": actor,
                "team": actor[0],
                "recipient_id": recipient,
                "outcome": outcome,
                "points": points,
                "status": status,
            }
        )

    if name in ("pass", "assist"):
        add("PASS", 0, 3, A, B)
    if name in ("made", "assist"):
        i = 4 if name == "assist" else 0
        add("SHOT_ATTEMPT", i, i + 4, B, outcome="MADE", points=2)
    if name == "unverified":
        add("SHOT_ATTEMPT", 0, 4, B, outcome="MADE", status="REVIEW")
    if name == "miss":
        add("SHOT_ATTEMPT", 0, 4, B, outcome="MISSED")
        add("REBOUND", 4, 6, C, outcome="DEFENSIVE", status="REVIEW")
    if name == "assist":
        add("ASSIST", 0, 8, A, B, status="REVIEW")
    if name == "opponent":
        add("TURNOVER", 0, 3, A, C, status="REVIEW")
    return {
        "source": "synthetic specification",
        "first_frame_id": 0,
        "last_frame_id": len(SCENES[name]) - 1,
        "event_types": KINDS,
        "events": labels,
    }


def inputs(name, arm, index):
    timeline, players, balls = [], [], []
    for i, (u, v, actor) in enumerate(SCENES[name]):
        time = (40 * i + 400 * int(arm == "pause" and i >= index)) / 1000
        key = {"clip_id": "fixture", "frame_id": i, "timestamp_s": time}
        track = None
        state = "IN_FLIGHT"
        if actor == "?":
            state = "CONTESTED"
        elif actor:
            state = "PLAYER_CONTROL"
            track = f"T{[A, B, C].index(actor)}"
            players.append(
                dict(
                    **key,
                    player_id=track,
                    temp_track_id=track,
                    team=actor[0],
                    persistent_id=None if arm == "temporary" and i == index else actor,
                )
            )
        timeline.append(dict(**key, state=state, controller=track))
        if i == index and arm == "offset":
            u += 60
        if i == index and arm == "drop":
            u = v = None
        balls.append(dict(**key, accepted=u is not None, raw_u=u, raw_v=v))
    return timeline, players, balls


def invalid_credits(rows, allowed):
    """Check exported contribution rows against independently specified actors and stats."""
    remaining = Counter()
    for event_id, label in allowed.items():
        if label["event_type"] == "PASS":
            stats = [
                ("passes", label["player_id"], 1),
                ("passes_received", label["recipient_id"], 1),
            ]
        else:
            actor = label["player_id"]
            stats = [("shot_attempts", actor, 1), (label["outcome"].lower(), actor, 1)]
            if label["points"]:
                stats.extend(
                    [
                        ("points", actor, 2),
                        ("field_goals_attempted", actor, 1),
                        ("field_goals_made", actor, 1),
                    ]
                )
        for stat, player, value in stats:
            for key in (None, player):
                remaining[event_id, label["team"], stat, key, value] += 1
    actual = Counter(
        (e["event_id"], e["team"], e["stat"], e["player_id"], e["value"]) for e in rows
    )
    return sum((actual - remaining).values())


def score(events, ref, contributions=()):
    report = evaluate(events, ref)
    labels = {r["event_id"]: r for r in ref["events"]}
    matched = {
        pair["prediction"]: labels[pair["reference"]]
        for block in report["per_type"].values()
        for pair in block["including_review"]["matched_events"]
    }
    c = Counter(reference=len(labels), missed=len(labels) - len(matched))
    allowed = {}
    detail = {}
    for r in labels.values():
        detail[r["event_type"]] = "missed"
    clean = True
    for e in events:
        if e["event_type"] not in KINDS:
            continue
        r = matched.get(e["event_id"])
        confirmed = e["status"] == "CONFIRMED"
        if not r:
            c["extra_confirmed" if confirmed else "extra_review"] += 1
            clean = False
            continue
        wrong = any(e.get(k) != r[k] for k in ("player_id", "recipient_id", "team"))
        outcome = e.get("outcome") != r["outcome"]
        value = e.get("points") != r["points"]
        if confirmed:
            if r["status"] == "CONFIRMED":
                allowed[e["event_id"]] = r
            c["wrong_actor"] += int(wrong)
            c["wrong_outcome"] += int(outcome or value)
            c["unverified"] += int(r["status"] != "CONFIRMED")
        else:
            c["review_wrong_known_outcome"] += int(
                outcome and e.get("outcome") not in (None, "UNKNOWN")
            )
            c["review_actor_diff"] += int(wrong)
            c["review_outcome_diff"] += int(outcome)
            c["downgraded"] += int(r["status"] == "CONFIRMED")
        c[e["status"].lower()] += 1
        detail[r["event_type"]] = e["status"].lower()
        clean &= not (wrong or outcome or value) and all(
            e[k] == r[k] for k in ("status", "start_frame_id", "end_frame_id")
        )
    c["invalid_credits"] = invalid_credits(contributions, allowed)
    return {"counts": c, "detail": detail, "clean_match": clean and not c["missed"]}


def case(folder, name, arm, index):
    folder.mkdir(parents=True, exist_ok=True)
    data = inputs(name, arm, index)
    for key, rows in zip(("timeline", "players", "ball_trajectory"), data, strict=True):
        pq.write_table(pa.Table.from_pylist(rows), folder / f"{key}.parquet")
    annotation = None
    if name in ANNOTATIONS:
        rows = possession_rows(*data)
        i, outcome, value = ANNOTATIONS[name]
        rows[i].update(shot_outcome=outcome, point_value=value)
        annotation = folder / "annotation.json"
        annotation.write_text(json.dumps(rows), encoding="utf8")
    out = folder / "out"
    summary = run(folder, out, hoop=RIM, oracle=annotation)
    events = json.loads((out / "events.json").read_bytes())
    ref = reference(name)
    (folder / "reference.json").write_text(json.dumps(ref), encoding="utf8")
    result = score(
        events, ref, json.loads((out / "box_score.json").read_bytes())["contributions"]
    )
    expected = sum(r["points"] or 0 for r in ref["events"])
    points = summary["confirmed_points"]
    result["points"] = points
    c = result["counts"]
    c["extra_points"] = max(0, points - expected)
    c["lost_points"] = max(0, expected - points)
    result["clean_match"] &= points == expected and not c["invalid_credits"]
    result["unsafe"] = any(
        c[k]
        for k in (
            "invalid_credits",
            "extra_points",
            "wrong_actor",
            "wrong_outcome",
            "unverified",
            "extra_confirmed",
        )
    )
    return result


def variants(name):
    for i, (_, _, actor) in enumerate(SCENES[name]):
        yield "drop", i
        if i:
            yield "pause", i
        if actor is None:
            yield "offset", i
        elif actor != "?":
            yield "temporary", i


def audit(root):
    root.mkdir(parents=True, exist_ok=False)
    cases = {}
    totals = {}

    def record(name, arm, i):
        key = f"{name}-{arm}-{i}"
        r = case(root / key, name, arm, i)
        cases[key] = r
        # Same scenes and references once per arm. All other positions reported separately.
        paired = i == (0 if arm in ("clean", "temporary") else 1)
        for bucket in [arm, "paired_" + arm] if paired else [arm]:
            totals.setdefault(bucket, Counter()).update(
                r["counts"] | Counter(cases=1, points=r["points"])
            )
        return r

    passed = [name for name in SCENES if record(name, "clean", 0)["clean_match"]]
    for name in passed:
        for arm, i in variants(name):
            record(name, arm, i)
    report = {
        "baseline_failures": sorted(set(SCENES) - set(passed)),
        "totals": totals,
        "unsafe": [k for k, v in cases.items() if v["unsafe"]],
        "cases": cases,
    }
    (root / "audit.json").write_bytes(
        json.dumps(report, sort_keys=True, indent=2).encode()
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    results = audit(p.parse_args().output)
    print(
        "Cases",
        len(results["cases"]),
        "baseline failures",
        results["baseline_failures"],
        "unsafe",
        results["unsafe"],
    )
