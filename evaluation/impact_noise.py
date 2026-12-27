"""Seeded, post-reconstruction stress tests on the reference control interval."""

import itertools

import numpy as np

from events.ball_player_association import features
from events.possession_temporal import infer
from scripts.possession_evaluation import match, oracle, score

CASES = (
    "random_gap",
    "block_gap",
    "false_ball",
    "stationary",
    "player_missing",
    "id_switch",
    "team_flip",
)


def perturb(clean, ids, labels, case, level, seed):
    """Change one factor on a contiguous run of labelled control frames."""
    rng = np.random.default_rng(seed)
    rows = [dict(f) for f in clean]
    if case == "noise":
        targets = ids
    elif case in ("random_gap", "false_ball"):
        targets = rng.choice(ids, size=level, replace=False)
    else:
        start = int(rng.integers(0, len(ids) - level + 1))
        targets = ids[start : start + level]
    first = clean[targets[0]]
    if case == "stationary":
        # A false static hit at the chest of the closest competing player.
        others = [
            p
            for p in first["features"]
            if not p["official"] and p["id"] != labels[first["frame_id"]]["expected"]
        ]
        if others:
            a, b, c, d = min(others, key=lambda p: p["chest"])["bounds"]
            point = (float((a + c) / 2), float(b + 0.36 * (d - b)))
        else:
            point = (float(first["u"] + 100), float(first["v"]))
    for i in targets:
        f = rows[i]
        if case in ("block_gap", "random_gap"):
            f.update(u=None, v=None, accepted=False)
        elif case == "noise":
            dx, dy = rng.normal(0, level, 2)
            f.update(u=float(f["u"] + dx), v=float(f["v"] + dy))
        elif case == "false_ball":
            dx, dy = rng.uniform(-250, 250, 2)
            f.update(u=float(f["u"] + dx), v=float(f["v"] + dy))
        elif case == "stationary":
            f.update(u=point[0], v=point[1])
        else:
            pid = labels[f["frame_id"]]["expected"]
            people = []
            for player in f["people"]:
                if player["id"] != pid:
                    people.append(player)
                elif case == "id_switch":
                    people.append(
                        dict(player, id="synthetic_fragment", temp="synthetic_fragment")
                    )
                elif case == "team_flip":
                    people.append(
                        dict(player, team={"A": "B", "B": "A"}[player["team"]])
                    )
                elif case != "player_missing":
                    raise ValueError(case)
            f["people"] = people
    return rows, len(targets)


def measure(rows, labels):
    output = infer(rows, "chest", "time")
    result = score(rows, output, labels)
    correct_team = 0
    for frame, pred in zip(rows, output, strict=True):
        truth = labels.get(frame["frame_id"], {})
        if truth.get("state") == "CONTROL" and pred["state"] == "PLAYER_CONTROL":
            correct_team += any(
                p["id"] == pred["controller"] and p["team"] == truth["team"]
                for p in frame["people"]
            )
    return {
        "team_correct": correct_team,
        **{
            k: v
            for k, v in result.items()
            if k not in ("intervals", "reliability", "confusion")
        },
    }


def sweep(frames, labels):
    """Each row is one perturbation of one real interval, not an independent clip."""
    clean = oracle(frames, labels, "ball_player")
    truth = dict(labels)
    ids = []
    for i, f in enumerate(clean):
        fid = f["frame_id"]
        label = labels.get(fid, {})
        if label.get("state") == "CONTROL":
            ref = match(f, label)
            if ref != label["subject"] or not label.get("u"):
                raise ValueError("Expected matched reference player and ball")
            truth[fid] = dict(label, expected=ref)
            ids.append(i)
    if len(ids) < 42 or any(
        clean[j]["frame_id"] != clean[i]["frame_id"] + 1
        for i, j in itertools.pairwise(ids)
    ):
        raise ValueError(
            "Expected a continuous control interval of at least 42 samples"
        )
    rows = [
        {
            "case": "clean",
            "level": 0,
            "unit": "frames",
            "seed": 0,
            "changed": 0,
            **measure(clean, truth),
        }
    ]
    for case in (*CASES, "noise"):
        noise = case == "noise"
        for level in (2, 10, 25, 50) if noise else (6, 18, 30, 42):
            for seed in range(10):
                altered, n = perturb(clean, ids, truth, case, level, seed)
                # Chest-only scoring has no motion history. Unchanged frames retain their features.
                changed = [
                    a
                    for a, b in zip(altered, clean, strict=True)
                    if a["people"] is not b["people"]
                    or (a["u"], a["v"]) != (b["u"], b["v"])
                ]
                features(changed)
                rows.append(
                    {
                        "case": case,
                        "level": level,
                        "unit": "sigma_px" if noise else "frames",
                        "seed": seed,
                        "changed": n,
                        **measure(altered, truth),
                    }
                )
    return rows
