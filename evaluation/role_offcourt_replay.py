"""Replay the frozen off-court veto on both historical regression splits."""

from collections import Counter, defaultdict
import json
import argparse
from pathlib import Path

import cv2
import numpy as np
from evaluation.team_role_improvement import frozen_inputs, scoring
from evaluation.role_detector_replay import sigmoid
from identification.role_forest import forest_score, load_forest
from evaluation.team_statistics import agreement
from evaluation.team_cache import BASE, SHA256, digest
from identification.role_classifier import GEOMETRY_DIM, features_for_rows
from identification.team_policy import apply_policy, abstain_team_assignments
from scripts.team_data import sources, reference, load_rows
from scripts.team_run import dump


def replay(root, cache, policy_path, cfg_path, freeze_path, out):
    out.mkdir(exist_ok=False, parents=True)
    cv2.setNumThreads(4)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    frozen_hash = digest(freeze_path)
    spec = json.loads(freeze_path.read_text(encoding="utf8"))
    if spec["winner"] is None:
        raise ValueError("No candidate selected on development games")
    base_policy = dict(cfg)
    base_policy.pop("detector_referee_guard")
    if base_policy != json.loads(policy_path.read_text(encoding="utf-8-sig")):
        raise ValueError("Detector policy must extend the supplied fitting policy")
    if spec["fitting_policy_sha256"] != digest(policy_path):
        raise ValueError("Frozen off-court model uses a different fitting policy")
    development = set(spec["development_games"])
    manifests = {split: root / f"{split}_frames.csv" for split in ("validation", "test")}
    games = {split: set(sources(path)) for split, path in manifests.items()}
    if development & (games["validation"] | games["test"]) or games["validation"] & games["test"]:
        raise ValueError("Development and historical regression games must be disjoint")
    model, cutoff = spec["spec"]["model"], spec["winner"]["cutoff"]
    base_ops = dict(role_model=cfg["role_model"], assignment_role_gate=cfg["assignment_role_gate"])
    guard_ops = dict(base_ops, detector_referee_guard=cfg["detector_referee_guard"])
    roles_report = {}
    diffs = {}
    for split in ("validation", "test"):
        if split == "validation":
            clips, refs, rows, _ = frozen_inputs(root, cache, split, [("adaptive","hsv"),("skin","hsv")])
        else:
            clips = sources(root/"test_frames.csv")
            refs = reference(root/"annotations/pair1.csv")
            if set(refs) != {(game, fid) for game, frames in clips.items() for fid in frames}:
                raise ValueError("Test references do not cover the frozen frames")
            for game, frames in clips.items():
                for frame, (t, source, calibration) in frames.items():
                    native = cache/game/f"{frame}.png"
                    record = json.loads(native.with_suffix(".proposals.json").read_text())
                    frame_hash = digest(source)
                    if record["identity"] != [BASE, frame_hash, SHA256] or digest(native) != frame_hash:
                        raise ValueError("Cached test detector input mismatch")
                    frames[frame] = t,native,calibration
            rows, _ = load_rows(clips,[("adaptive","hsv"),("skin","hsv")])
        detected_guard = apply_policy(rows, clips, cfg["policy"], **guard_ops)
        referee = apply_policy(rows, clips, cfg["policy"], **base_ops)
        feature_set = spec["spec"]["matrix"]
        if feature_set == "combined_texture":
            role, texture = features_for_rows(rows, clips, include_texture=True)
            x = np.c_[role, texture]
        else:
            x = features_for_rows(rows, clips)
            if feature_set == "geometry":
                x = x[:, :GEOMETRY_DIM]
        if spec["spec"]["algorithm"] == "forest":
            scores = forest_score(load_forest(model), x)
        else:
            w = np.asarray(model["weights"])
            scores = sigmoid((x - model["mean"]) / model["scale"] @ w[1:] + w[0])
        offcourt = abstain_team_assignments(rows, detected_guard, scores, cutoff,
                                           score_field="offcourt_score", reason="offcourt_abstention")
        out_rows = {}
        result = {}
        for name, predictions in (("referee_gate",referee),("detector_forest",detected_guard),("offcourt_veto",offcourt)):
            result[name] = {}
            paired, summary = scoring(predictions,refs,clips,split)
            out_rows[name] = paired
            result[name]["team"] = summary
            result[name]["roles"] = {}
            for subset in ("all", *clips):
                groups = defaultdict(Counter)
                for r in paired:
                    if (subset != "all" and r["clip_id"] != subset) or r["truth"] in ("UNKNOWN", None):
                        continue
                    counts = groups[r["role"] or "unlabeled"]
                    counts["annotated"] += 1
                    counts["matched"] += r["box"] is not None
                    counts["assigned"] += r["team"] in ("A","B")
                    counts["correct"] += r["truth"] in ("A","B") and r["truth"] == r["team"]
                result[name]["roles"][subset] = dict(groups)
        base = out_rows["referee_gate"]
        flips = {}
        for game in clips:
            pr = Counter(r["team"] == r["truth"] for r in base if r["clip_id"] == game and r["truth"] in ("A","B") and r["team"] in ("A","B"))
            flips[game] = pr[False] > pr[True]
        changed = {}
        for previous, current in (("referee_gate","detector_forest"),("detector_forest","offcourt_veto")):
            key = f"{previous}_to_{current}"
            changed[key] = []
            for before, after in zip(out_rows[previous],out_rows[current],strict=True):
                identity = ("clip_id","frame_id","temp_track_id","truth","role","reference_box","box")
                if any(before[k] != after[k] for k in identity):
                    raise ValueError("Historical paired observations differ")
                if before["team"] == after["team"]:
                    continue
                truth = before["truth"]
                game = before["clip_id"]
                preserve = truth in ("A","B") and before["team"] in ("A","B")
                fixed = preserve and before["team"] == truth
                aligned = preserve and (before["team"] != truth if flips[game] else before["team"] == truth)
                changed[key].append(dict({k: before[k] for k in identity},
                                         previous=before["team"], current=after["team"],
                                         lost_correct_fixed=fixed, lost_correct_aligned=aligned))
        second = {k:r for k,r in reference(root/"annotations/audit.csv").items() if k in refs}
        result["audit_agreement"] = agreement(refs,second)
        roles_report[split] = result
        diffs[split] = changed
        for name in ("referee_gate","detector_forest","offcourt_veto"):
            m=result[name]["team"]
            print(split,name,[m[k] for k in ("correct","aligned_correct","matched","other_assigned","referee_assigned")])
        for key, changes in changed.items():
            print(key,Counter(r["role"] for r in changes),sum(r["lost_correct_fixed"] for r in changes),
                  sum(r["lost_correct_aligned"] for r in changes))
    if digest(freeze_path) != frozen_hash:
        raise ValueError("Frozen model changed during replay")
    dump(out / "result.json", dict(
        frozen_sha256=frozen_hash, detector_policy_sha256=digest(cfg_path),
        historical_manifest_sha256={split: digest(path) for split, path in manifests.items()},
        historical_label_sha256={name: digest(root / "annotations" / name)
                                 for name in ("pair1.csv", "pair2.csv", "pair3.csv", "pair4.csv", "audit.csv")},
        splits=roles_report,
    ))
    dump(out/"changed_rows.json",diffs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/games_01"))
    parser.add_argument("--cache", type=Path, default=Path("runs/team_cache_01"))
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--detector-policy", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    replay(args.data, args.cache, args.policy, args.detector_policy, args.frozen, args.out)
