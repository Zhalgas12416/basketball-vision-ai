"""Opt-in C.2R synthetic audit. No model, oracle or reference access in proposals."""

import argparse
import itertools
import json
from collections import Counter, defaultdict
from hashlib import sha256
from math import dist, isfinite
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from evaluation import evidence_audit as base
from evaluation.event_replay import align
from scripts.basketball_run import box_scores, possession_rows, review_queue, run

PIN = "6a6724788ca680e6e244b187f2b861629dbb6afafd56af1b33e6cc356436637b"
HOOP = (135, 57, 165, 63)
PASS = [
    (220, 120, "A#7"),
    (195, 115, None),
    (170, 110, None),
    (145, 105, None),
    (120, 100, "A#8"),
]
ARC = [
    (224, 125, "B#6"),
    (192, 70, None),
    (171, 33, None),
    (160, 42, None),
    (152, 56, None),
    (149, 79, None),
]


def challenge():
    """Independent geometry and explicit truth. None actor denotes a flight."""
    for scene, path, kind in [
        ("diagonal", PASS, "PASS"),
        ("switch", PASS[:-1] + [(120, 100, "B#8")], "TURNOVER"),
        ("arc", ARC, "SHOT_ATTEMPT"),
    ]:
        for tick in (25, 50, 60):
            for step in (0, 180, 440):
                yield f"{scene}-{tick}-{step}", path, tick, step, kind
    for name, path, step in [
        ("contest", PASS[:1] + [(195, 115, "?")] + PASS[2:], 0),
        ("outside", PASS[:2] + [(170, 110, "OUT")] + PASS[3:], 0),
        ("reverse", PASS[:1] + [(135, 103, None)] + PASS[2:], 0),
        ("offset", PASS[:1] + [(195, 185, None)] + PASS[2:], 0),
        ("same", PASS[:-1] + [(120, 100, "A#7")], 0),
        ("anonymous", PASS[:-1] + [(120, 100, "temp")], 0),
        ("double", PASS[:1] + [(None, None, None)] + PASS[2:], 0),
        ("long", PASS, 700),
        ("skip", PASS, 0),
        ("shallow", [(x, max(y, 58), a) for x, y, a in ARC], 0),
        ("exit", ARC[:-1] + [(40, 79, None)], 0),
        ("rising", ARC[:-2], 0),
    ]:
        yield name, path, 40, step, None


def challenge_data(name, path, tick, step, kind):
    timeline, players, balls = [], [], []
    for i, (u, v, who) in enumerate(path):
        key = {
            "clip_id": "synthetic",
            "frame_id": i + int(name == "skip" and i >= 2),
            "timestamp_s": (i * tick + ((step - tick) if step and i >= 2 else 0))
            / 1000,
        }
        state = {None: "IN_FLIGHT", "?": "CONTESTED", "OUT": "OUT_OF_VIEW"}.get(
            who, "PLAYER_CONTROL"
        )
        actor = who if state == "PLAYER_CONTROL" else None
        timeline.append(dict(**key, state=state, controller=actor))
        if actor:
            players.append(
                dict(
                    **key,
                    player_id=actor,
                    team=actor[0] if actor != "temp" else "A",
                    persistent_id=actor if actor != "temp" else None,
                    temp_track_id="t" + actor,
                )
            )
        if not step and i == 2:
            u = v = None
        balls.append(dict(**key, accepted=u is not None, raw_u=u, raw_v=v))
    labels = []
    if kind:
        labels.append(
            {
                "event_id": "R0",
                "event_type": kind,
                "start_frame_id": 0,
                "end_frame_id": len(path) - 1,
                "team": path[0][2][0],
                "player_id": path[0][2],
                "recipient_id": path[-1][2],
                "outcome": None,
                "points": None,
                "status": "REVIEW",
            }
        )
    return (timeline, players, balls), labels


def named(r):
    return (
        r["state"] == "PLAYER_CONTROL"
        and r["possession_status"] == "CONFIRMED_IDENTITY"
        and r["controller"]
        and r["controller_team"] in ("A", "B")
    )


def supported(span):
    """One defect only. Return actual observed points, never inferred coordinates."""
    steps = []
    for a, b in itertools.pairwise(span):
        dt = b["timestamp_s"] - a["timestamp_s"]
        if (
            a["clip_id"] != b["clip_id"]
            or b["frame_id"] != a["frame_id"] + 1
            or not 0 < dt <= 0.450000001
        ):
            return None
        if dt > 0.120000001:
            steps.append(b["frame_id"])
    if span[-1]["timestamp_s"] - span[0]["timestamp_s"] > 0.8:
        return None
    points = []
    for i, r in enumerate(span):
        x, y = r["ball_u"], r["ball_v"]
        if x is None and y is None:
            if (
                steps
                or not 0 < i < len(span) - 1
                or r["state"] != "IN_FLIGHT"
                or span[i + 1]["timestamp_s"] - span[i - 1]["timestamp_s"] > 0.120000001
            ):
                return None
            steps.append(r["frame_id"])
        elif x is None or y is None or not (isfinite(x) and isfinite(y)):
            return None
        else:
            points.append((x, y))
    if len(steps) == 1:
        return points, steps[0]


def transfer(points, cx, cy, width):
    x, y = points[0]
    dx, dy = points[-1][0] - x, points[-1][1] - y
    d = dist(points[0], points[-1])
    if len(points) < 3 or d < 20 or min(v for _, v in points) < cy + 0.5 * width:
        return False
    progress = [((u - x) * dx + (v - y) * dy) / d**2 for u, v in points]
    return (
        all(a < b for a, b in itertools.pairwise(progress))
        and any(0.2 <= p <= 0.8 for p in progress)
        and all(abs((u - x) * dy - (v - y) * dx) <= 0.2 * d**2 for u, v in points)
    )


def arc(points, cx, cy, width):
    if len(points) < 4 or points[0][1] <= cy:
        return False
    peak = min(range(len(points)), key=lambda i: points[i][1])
    direction = 1 if cx > points[0][0] else -1
    return (
        points[peak][1] <= cy - 0.35 * width
        and points[-1][1] >= cy
        and all(abs(x - cx) <= 1.5 * width for x, _ in points[peak:])
        and all(
            (b[0] - a[0]) * direction >= 0
            and (b[1] < a[1] if i < peak else b[1] > a[1])
            for i, (a, b) in enumerate(itertools.pairwise(points))
        )
    )


def proposals(rows, rim):
    left, top, right, bottom = rim
    geometry = ((left + right) / 2, (top + bottom) / 2, right - left)
    for i, start in enumerate(rows):
        if not named(start):
            continue
        j = i + 1
        while j < len(rows) and rows[j]["state"] == "IN_FLIGHT":
            j += 1
        if j - i < 3 or (j < len(rows) and not named(rows[j])):
            continue
        end = rows[j] if j < len(rows) else None
        if end and end["controller"] == start["controller"]:
            continue
        span = rows[i : j + 1]
        evidence = supported(span)
        if not evidence:
            continue
        points, at = evidence
        recipient = None
        if end and transfer(points, *geometry):
            recipient = end["controller"]
            kind = (
                "PASS"
                if end["controller_team"] == start["controller_team"]
                else "TURNOVER"
            )
        elif arc(points[:-1] if end else points, *geometry):
            if end:
                span = span[:-1]
                if at > span[-1]["frame_id"] or span[-1]["ball_u"] is None:
                    continue
            kind = "SHOT_ATTEMPT"
        else:
            continue
        yield {
            "event_type": kind,
            "event_id": f"RSC-{start['frame_id']}",
            "status": "REVIEW",
            "points": None,
            "confidence": None,
            "team": start["controller_team"],
            "player_id": start["controller"],
            "recipient_id": recipient,
            "outcome": "UNKNOWN" if kind == "SHOT_ATTEMPT" else None,
            "start_frame_id": start["frame_id"],
            "end_frame_id": span[-1]["frame_id"],
            "timestamp_s": start["timestamp_s"],
            "end_timestamp_s": span[-1]["timestamp_s"],
            "break_frame": at,
            "reason": "missing" if len(points) < len(span) else "pause",
            "evidence": [
                {
                    "kind": "observed",
                    "frame_id": r["frame_id"],
                    "timestamp_s": r["timestamp_s"],
                    "ball_u": r["ball_u"],
                    "ball_v": r["ball_v"],
                }
                for r in span
                if r["ball_u"] is not None
            ],
        }


def matches(events, labels):
    result = {}
    for k in base.KINDS:
        for e, r in align(
            [
                e
                for e in events
                if e["event_type"] == k and e["status"] in ("REVIEW", "CONFIRMED")
            ],
            [r for r in labels if r["event_type"] == k],
        ):
            result[r["event_id"]] = e
    return result


def compare(folder, rim, labels):
    data = [
        pq.read_table(folder / (name + ".parquet")).to_pylist()
        for name in ("timeline", "players", "ball_trajectory")
    ]
    rows = possession_rows(*data)
    # The proposer sees no original events, annotations or truth.
    proposed = list(proposals(rows, rim))
    events = json.loads((folder / "out/events.json").read_bytes())
    added = [
        e
        for e in proposed
        if not any(
            b["event_type"] in base.KINDS
            and b["start_frame_id"] < e["end_frame_id"]
            and e["start_frame_id"] < b["end_frame_id"]
            for b in events
        )
    ]
    combined = events + added
    original = json.loads((folder / "out/box_score.json").read_bytes())
    new = box_scores(combined)
    queue = review_queue(combined, new, rows[0]["timestamp_s"])
    violations = []
    for key in ("teams", "players", "contributions"):
        if original[key] != new[key]:
            violations.append(key)
    for e in added:
        if (
            e["status"] != "REVIEW"
            or e["points"] is not None
            or e["outcome"] not in (None, "UNKNOWN")
            or e["event_id"] not in {r["event_id"] for r in queue}
        ):
            violations.append(e["event_id"])
    before = matches(events, labels)
    after = matches(combined, labels)
    gained = {}
    lost = []
    for r in labels:
        key = r["event_id"]
        if key in before:
            if after.get(key) != before[key]:
                lost.append(key)
        elif key in after:
            e = after[key]
            if e in added and all(
                e[k] == r[k] for k in ("team", "player_id", "recipient_id")
            ):
                gained[key] = e["event_id"]
            else:
                violations.append(key)
    extras = [e["event_id"] for e in added if e["event_id"] not in gained.values()]
    return {
        "existing": [e["event_type"] for e in events if e["event_type"] in base.KINDS],
        "before": list(before),
        "gained": gained,
        "lost": lost,
        "extra": extras,
        "violations": violations,
        "added": added,
        "labels": {r["event_id"]: r["event_type"] for r in labels},
    }


def summary(cases):
    totals = defaultdict(Counter)
    gains = []
    losses = []
    extra = []
    violations = []
    for key, item in cases.items():
        arm = key.split("-")[1]
        extra.extend(key + ":" + v for v in item["extra"])
        violations.extend(key + ":" + v for v in item["violations"])
        if arm == "clean" and item["added"]:
            violations.append(key)
        for rid, kind in item["labels"].items():
            tag = f"{key}:{rid}"
            hit = rid in item["before"]
            gain = rid in item["gained"]
            loss = rid in item["lost"]
            if gain:
                gains.append(tag)
            if loss:
                losses.append(tag)
            for group in [arm, arm + "/" + kind, "total"]:
                totals[group].update(
                    references=1,
                    before=int(hit),
                    gains=int(gain),
                    losses=int(loss),
                    after=int(hit) + int(gain) - int(loss),
                )
    return {
        "counts": totals,
        "gains": gains,
        "losses": losses,
        "extra": extra,
        "violations": violations,
    }


def audit(root):
    folder = root / "baseline"
    root.mkdir(parents=True, exist_ok=False)
    raw = base.audit(folder)
    if sha256((folder / "audit.json").read_bytes()).hexdigest() != PIN:
        raise ValueError("C.2M baseline digest mismatch")
    cases = {}
    for key in raw["cases"]:
        path = folder / key
        labels = json.loads((path / "reference.json").read_bytes())["events"]
        cases[key] = compare(path, base.RIM, labels)
    fixed = summary(cases)
    new = {}
    for args in challenge():
        key = "new-" + args[0]
        path = root / key
        path.mkdir()
        data, labels = challenge_data(*args)
        for name, rows in zip(
            ("timeline", "players", "ball_trajectory"), data, strict=True
        ):
            pq.write_table(pa.Table.from_pylist(rows), path / (name + ".parquet"))
        run(path, path / "out", hoop=HOOP)
        new[key] = compare(path, HOOP, labels)
    stress = summary(new)
    count = sum(fixed["counts"][arm]["gains"] for arm in ("drop", "pause"))
    passed = count >= 15 and not any(
        r[k] for r in (fixed, stress) for k in ("losses", "extra", "violations")
    )
    result = {
        "baseline_sha256": PIN,
        "fixed": fixed,
        "challenge": stress,
        "pass_gate": passed,
        "recovered": count,
        "cases": cases | new,
    }
    (root / "comparison.json").write_bytes(
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False).encode()
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    report = audit(parser.parse_args().output)
    print("Recovered", report["recovered"], "of 71. Gate", report["pass_gate"])
