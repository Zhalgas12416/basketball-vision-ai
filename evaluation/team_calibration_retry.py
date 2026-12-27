"""Replay the optional delayed calibration on the historical team splits."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2

from evaluation.team_cache import digest
from evaluation.team_role_improvement import frozen_inputs, scoring
from identification import team_calibration
from identification.team_policy import apply_policy
from scripts.team_run import dump


ROW_KEY = ("clip_id", "frame_id", "temp_track_id", "box", "timestamp_s", "calibration")
TEAM_FIELDS = ("team", "p_a", "confidence", "reason", "evidence", "prototypes", "version")


def replay(root, cache, policy_path, freeze_path, out):
    cv2.setNumThreads(4)
    cfg = json.loads(policy_path.read_text(encoding="utf-8-sig"))
    frozen = json.loads(freeze_path.read_text(encoding="utf8"))
    expected = [team_calibration.MIN_TRACKS_PER_TEAM, 1, team_calibration.MIN_DISTANCE_MARGIN,
                team_calibration.MIN_SEPARATION, False]
    if frozen["parameters"] != expected or frozen["max_later_frames"] != team_calibration.MAX_ADDITIONAL_FRAMES:
        raise ValueError("Frozen selection differs from the runtime calibration settings")
    if cfg["policy"].get("retry_calibration") or "detector_referee_guard" not in cfg:
        raise ValueError("Expected the frozen detector referee policy without calibration retry")
    switched = dict(cfg["policy"], retry_calibration=True)
    gates = dict(role_model=cfg["role_model"], assignment_role_gate=cfg["assignment_role_gate"],
                 detector_referee_guard=cfg["detector_referee_guard"])
    reports = {}
    changes = {}
    for split in ("validation", "test"):
        clips, refs, rows, _ = frozen_inputs(root, cache, split, [("adaptive", "hsv"), ("skin", "hsv")])
        if set(refs) != {(game, frame) for game, frames in clips.items() for frame in frames}:
            raise ValueError(f"Incomplete {split} reference coverage")
        incumbent = apply_policy(rows, clips, cfg["policy"], **gates)
        candidate = apply_policy(rows, clips, switched, **gates)
        initialized = {r["clip_id"] for r in incumbent if r["prototypes"] is not None}
        for before, after in zip(incumbent, candidate, strict=True):
            if any(before[k] != after[k] for k in ROW_KEY):
                raise ValueError("Calibration retry changed a source observation")
            if before["clip_id"] in initialized and any(before[k] != after[k] for k in TEAM_FIELDS):
                raise ValueError("Calibration retry changed an already initialized game")
        baseline, metrics_before = scoring(incumbent, refs, clips, split)
        updated, metrics_after = scoring(candidate, refs, clips, split)
        key = ("clip_id", "frame_id", "temp_track_id", "truth", "role", "box", "reference_box")
        changed = []
        for before, after in zip(baseline, updated, strict=True):
            if any(before[k] != after[k] for k in key):
                raise ValueError("Calibration retry changed the evaluation pairing")
            if before["team"] != after["team"]:
                changed.append(dict({k: before[k] for k in key}, old=before["team"], new=after["team"]))
        changes[split] = changed
        reports[split] = dict(
            before=metrics_before, after=metrics_after, unchanged_initialized_games=sorted(initialized),
            first_assignment_s={
                game: next((r["timestamp_s"] for r in candidate if r["clip_id"] == game and r["team"] in ("A", "B")), None)
                for game in clips
            },
        )
        print(split, Counter((r["truth"], r["old"], r["new"]) for r in changed))
    out.mkdir(exist_ok=False, parents=True)
    dump(out / "results.json", dict(frozen_sha256=digest(freeze_path), policy_sha256=digest(policy_path),
                                    reports=reports))
    dump(out / "changed_rows.json", changes)
    dump(out / "retry_policy.json", dict(cfg, policy=switched))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/games_01"))
    parser.add_argument("--cache", type=Path, default=Path("runs/team_cache_01"))
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    replay(args.data, args.cache, args.policy, args.frozen, args.out)
