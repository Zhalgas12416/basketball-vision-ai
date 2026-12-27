"""Frozen role and team regression. The final report is the completion marker."""

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np
import PIL

from adapters import yolox
from evaluation import coco_role_replay as role
from evaluation import team_detector_replay as team
from evaluation.role_detector_replay import read_json
from evaluation.team_cache import digest

FILES = {"policy", "proposals", "detection", "teams", "roles"}
HASHES = (FILES - {"roles"}) | {"manifest", "annotations", "images"}


def validate(cfg):
    if (
        set(cfg)
        != FILES | {"root", "output", "version", "sha256", "expected_counts_sha256"}
        or cfg["version"] != 1
    ):
        raise ValueError("Expected multigame configuration version 1 with exact keys")
    if set(cfg["sha256"]) != HASHES:
        raise ValueError("Incomplete input lock")
    for key in FILES | {"root", "output"}:
        if not isinstance(cfg[key], str) or not cfg[key].strip():
            raise ValueError(f"Invalid path for {key}")
    if Path(cfg["proposals"]).name != "final.jsonl":
        raise ValueError("Expected the final proposal split")


def check_groups(groups):
    seen = set()
    for name in ("development", "calibration", "final"):
        games = groups[name]
        if not games or len(set(games)) != len(games) or seen.intersection(games):
            raise ValueError(f"Empty or overlapping game split {name}")
        seen.update(games)


def verify(cfg):
    validate(cfg)
    root = Path(cfg["root"]).expanduser().resolve()
    paths = {k: root / cfg[k] for k in FILES}
    paths["manifest"] = paths["proposals"].parent / "manifest.json"
    paths["annotations"] = paths["roles"] / "_annotations.coco.json"
    for key in sorted(HASHES - {"images"}):
        if digest(paths[key]) != cfg["sha256"][key]:
            raise ValueError(f"Input changed: {key}")
    groups = read_json(paths["manifest"])["games"]
    check_groups(groups)
    images = read_json(paths["annotations"])["images"]
    sources = {}
    for item in images:
        name = item["file_name"]
        if Path(name).name != name or name in sources:
            raise ValueError("Duplicate or invalid image name")
        sources[name] = digest(paths["roles"] / name)
    if (
        len(set(sources.values())) != len(images)
        or hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
        != cfg["sha256"]["images"]
    ):
        raise ValueError("Duplicate or changed role images")
    if digest(yolox.MODEL) != yolox.SHA256:
        raise ValueError("YOLOX checksum mismatch")
    return paths, set(groups["final"]), {role.game_name(k) for k in sources}


def ratio(a, b):
    return a / b if b else None


def team_metrics(c):
    return {
        "detection_recall": ratio(c["matched_players"], c["annotated_players"]),
        "assigned_coverage": ratio(c["team_assigned"], c["team_labeled"]),
        "aligned_precision": ratio(c["aligned_correct"], c["team_assigned"]),
        "aligned_recall": ratio(c["aligned_correct"], c["team_labeled"]),
        "fixed_recall": ratio(c["fixed_correct"], c["team_labeled"]),
        "referee_assignment_rate": ratio(c["assigned_referees"], c["matched_referees"]),
    }


def role_metrics(c):
    p, r = c.get("player", {}), c.get("referee", {})
    n = p.get("observed", 0)
    m = r.get("observed", 0)
    kept = p.get("guard_accepted", 0)
    return {
        "matched_player_retention": ratio(kept, n),
        "player_recall": ratio(kept, n + p.get("missed_by_detector", 0)),
        "matched_referee_rejection": ratio(m - r.get("guard_accepted", 0), m),
    }


def report(out, games, external):
    t = read_json(out / "team/results.json")["results"]["detector_guard"]
    r = read_json(out / "role/results.json")
    if set(t["per_game"]) != games or set(r["per_game"]) != external:
        raise ValueError("Incomplete game coverage")
    rows = []
    for game, c in sorted(t["per_game"].items()):
        rows.append(dict(dataset="ebard", game=game, **c, **team_metrics(c)))
    for game, item in sorted(r["per_game"].items()):
        counts = {
            k: {
                **item["counts"].get(k, {}),
                "missed_by_detector": item["missed_by_detector"].get(k, 0),
            }
            for k in ("player", "referee")
        }
        flat = {
            f"{k}_{name}": value for k, c in counts.items() for name, value in c.items()
        }
        rows.append(dict(dataset="coco", game=game, **flat, **role_metrics(counts)))
    with (out / "per_game.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)
    return {
        "ebard": dict(games=len(games), counts=t["total"], **team_metrics(t["total"])),
        "coco": dict(
            games=len(external), counts=r["total"], **role_metrics(r["total"])
        ),
    }


def save(path, data):
    path.write_text(
        json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def check_regression(out, expected):
    t = read_json(out / "team/results.json")["results"]["detector_guard"]["per_game"]
    r = read_json(out / "role/results.json")["per_game"]
    data = [t, {g: [v["counts"], v["missed_by_detector"]] for g, v in r.items()}]
    observed = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    save(out / "comparison.json", {"expected": expected, "observed": observed})
    if observed != expected:
        raise ValueError(f"Per-game counts changed. Inspect {out / 'per_game.csv'}")


def run(config):
    start = time.perf_counter()
    cfg = read_json(config)
    paths, games, external = verify(cfg)
    dest = Path(cfg["output"]).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="regression-", dir=dest))
    print(f"Local regression output {out}", flush=True)
    save(
        out / "config.json",
        dict(
            cfg,
            root=str(Path(cfg["root"]).expanduser().resolve()),
            output=str(dest.resolve()),
        ),
    )
    save(
        out / "environment.json",
        {
            "commit": git("rev-parse", "HEAD"),
            "changes": git("status", "--porcelain"),
            "python": sys.version,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "pillow": PIL.__version__,
            "detector": yolox.SHA256,
        },
    )
    verified = time.perf_counter()
    with (out / "replay.log").open("w", encoding="utf8") as f, redirect_stdout(f):
        team.run(
            paths["detection"],
            paths["teams"],
            paths["proposals"],
            paths["policy"],
            out / "team",
        )
        middle = time.perf_counter()
        role.run(paths["roles"], paths["policy"], out / "role")
    metrics = report(out, games, external)
    save(out / "metrics.json", metrics)
    check_regression(out, cfg["expected_counts_sha256"])
    end = time.perf_counter()
    save(
        out / "complete.json",
        {
            "status": "regression_only",
            "metrics_sha256": digest(out / "metrics.json"),
            "per_game_sha256": digest(out / "per_game.csv"),
            "seconds": {
                "verify": verified - start,
                "team": middle - verified,
                "role_and_report": end - middle,
                "total": end - start,
            },
        },
    )
    for name, m in metrics.items():
        print(
            name,
            {
                k: round(v, 4) if isinstance(v, float) else v
                for k, v in m.items()
                if k != "counts"
            },
        )
    return out
