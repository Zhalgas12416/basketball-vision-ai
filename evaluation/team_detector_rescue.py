"""Evaluate supplemental YOLOX boxes without changing fitted team prototypes."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from adapters.active_player import cues
from adapters.base_tracker import Observation
from adapters.player_cues import MotionSupport
from configs.team_classification import CANDIDATE, MAX_RELATIVE_DISTANCE
from evaluation.role_detector_cache import match_detections
from evaluation.role_detector_expansion import additions
from evaluation.role_detector_replay import read_json, verify_cache
from evaluation.role_ebard import frames_from_archive, read_frame
from evaluation.team_cache import digest
from evaluation.team_detector_replay import collect, score, TEAMS
from identification.foreground_features import extract
from identification.role_classifier import role_features, score_role
from identification.role_forest import forest_score, load_forest
from identification.role_texture import texture_features
from identification.team_clustering import distances
from identification.team_policy import abstain_team_assignments, predict_rows
from scripts.team_run import dump


CONFIDENCE = (.25, .35, .45, .50, .60, .70)
ROLE_SCORE = (.25, .35, .50, .65, .80, .90, .95, .98, 1.)


def scored_additions(proposals, base, image, cfg, model, centers):
    """Native boxes, coordinates, role scores, and frozen prototypes produce labeled supplements."""
    if not proposals:
        return []
    people = [
        Observation(base["game"], base["frame"], 0., "player", box, "yolox", temp_track_id=str(i))
        for i, box in enumerate([r["box"] for r in base["detections"]] + [p[:4] for p in proposals])
    ]
    signals = cues(image, image.size, people, 0., MotionSupport())[-len(proposals):]
    rgb = np.asarray(image)
    role = np.asarray([role_features(rgb, p[:4], signal) for p, signal in zip(proposals, signals, strict=True)])
    texture = np.asarray([texture_features(rgb, p[:4]) for p in proposals])
    combined = score_role(cfg["role_model"], role)
    referee = score_role(cfg["assignment_role_gate"]["model"], role)
    guard = forest_score(model, np.c_[role, texture])
    output = []
    for i, p in enumerate(proposals):
        team = "UNKNOWN"
        features = extract(rgb, p[:4], variant=cfg["policy"]["feature"])
        if centers is not None and features is not None:
            a, b = distances(np.asarray([features]), centers)[0]
            separation = np.linalg.norm(centers[0] - centers[1])
            ratio = b / max(a + b, 1e-12)
            if min(a, b) <= MAX_RELATIVE_DISTANCE * separation and max(ratio, 1 - ratio) >= CANDIDATE["threshold"]:
                team = "A" if a < b else "B"
        if combined[i] < cfg["policy"]["role_threshold"] or referee[i] < cfg["assignment_role_gate"]["threshold"]:
            team = "AMBIGUOUS"
        output.append(dict(box=p[:4], confidence=p[4], team=team, guard_score=float(guard[i])))
    return output


def prepared(det_path, crop_path, original, extra_path, policy_path):
    manifest, games = verify_cache(original, original.stem)
    extra_meta = read_json(extra_path / "manifest.json")
    extra_data = extra_path / "proposals.jsonl"
    source = read_json(original.parent / "manifest.json")
    if (manifest != extra_meta["original_manifest_sha256"] or
            digest(original) != extra_meta["original_features_sha256"] or
            digest(extra_data) != extra_meta["candidate_rows_sha256"] or
            digest(det_path) != source["archive_sha256"]):
        raise ValueError("Expansion inputs differ from the frozen cache")
    cfg = read_json(policy_path)
    policy = cfg["policy"]
    if (policy["feature"], policy["method"], policy["gate"]) != ("core_shorts", "supported_pair", "role"):
        raise ValueError("Expected the frozen core-shorts, supported-pair and role policy")
    if policy.get("retry_calibration"):
        raise ValueError("Use the frozen referee guard without calibration retry")
    gate = cfg["assignment_role_gate"]
    guard = cfg["detector_referee_guard"]
    model = load_forest(guard["forest"])
    with ZipFile(det_path) as det, ZipFile(crop_path) as crops:
        rows, truth, x, texture, *_ = collect(det, crops, original,
                                              dict(calibration_frames=2, games=sorted(games)))
        combined = score_role(cfg["role_model"], x)
        base = predict_rows(rows, policy, combined)
        base = abstain_team_assignments(rows, base, score_role(gate["model"], x), gate["threshold"])
        base = abstain_team_assignments(rows, base, forest_score(model, np.c_[x, texture]), guard["threshold"])
        grouped = defaultdict(list)
        for row in base:
            grouped[row["clip_id"], row["frame_id"]].append(row)
        excluded = source["excluded_calibration_frames"] if original.stem == "development" else {}
        frames = frames_from_archive(det, games, excluded)
        extra = {mode: {} for mode in extra_meta["modes"]}
        with original.open(encoding="utf8") as old, extra_data.open(encoding="utf8") as new:
            for old_line, new_line, key in zip(old, new, frames, strict=True):
                before, proposals = json.loads(old_line), json.loads(new_line)
                if (before["game"], before["frame"]) != key or (proposals["game"], proposals["frame"]) != key:
                    raise ValueError("Expansion cache frame mismatch")
                if key not in truth:
                    continue
                image, _ = read_frame(det, frames[key], Counter())
                baseline = grouped[key]
                centers = np.asarray(baseline[0]["prototypes"]) if baseline and baseline[0]["prototypes"] else None
                for mode, candidates in proposals["alternatives"].items():
                    boxes = additions(candidates, before["detections"], extra_meta["minimum_score"])
                    extra[mode][key] = scored_additions(boxes, before, image, cfg, model, centers)
    return truth, base, grouped, extra, guard["threshold"], extra_meta


def score_mapping(rows, truth, alignment):
    result = {}
    for row in rows:
        key = row["clip_id"], row["frame_id"]
        i = row["truth_index"]
        if key not in truth or i is None:
            continue
        role, _, label = truth[key][i]
        team = row["team"]
        if alignment.get(key[0]) and team in TEAMS:
            team = "B" if team == "A" else "A"
        result[*key, i] = (role, label is not None and team == label["team"], team in TEAMS)
    return result


def locked_alignment(rows, truth):
    fixed = score_mapping(rows, truth, {})
    votes = defaultdict(Counter)
    for key, (role, correct, accepted) in fixed.items():
        if role == "player" and accepted and truth[key[:2]][key[2]][2] is not None:
            votes[key[0]][correct] += 1
    return {game: counts[False] > counts[True] for game, counts in votes.items()}


def expanded_rows(truth, grouped, hypotheses, confidence, role_threshold):
    rows = []
    for key, labels in truth.items():
        game, frame = key
        original = grouped[key]
        supplements = [
            dict(row, clip_id=game, frame_id=frame, temp_track_id=f"{frame}/rescue/{i}",
                 prototypes=None, team=row["team"] if row["guard_score"] >= role_threshold else "AMBIGUOUS")
            for i, row in enumerate(hypotheses[key]) if row["confidence"] >= confidence
        ]
        references = [dict(role=role, box=b) for role, b, _ in labels]
        rows.extend(match_detections(references, original + supplements))
    return rows


def paired_counts(truth, base_map, candidate_map):
    result = defaultdict(Counter)
    changed = []
    for key in sorted(base_map.keys() | candidate_map.keys()):
        before = base_map.get(key)
        after = candidate_map.get(key)
        if before == after:
            continue
        role, box, label = truth[key[:2]][key[2]]
        count = result[key[0]]
        if role == "player":
            count["player_matches_gained"] += before is None and after is not None
            count["player_matches_lost"] += before is not None and after is None
            count["player_assignments_lost"] += bool(before and before[2]) and not bool(after and after[2])
            count["correct_gained"] += bool(after and after[1]) and not bool(before and before[1])
            count["correct_lost"] += bool(before and before[1]) and not bool(after and after[1])
        if role == "referee":
            count["referee_assignments_added"] += bool(after and after[2]) and not bool(before and before[2])
            count["referee_assignments_removed"] += bool(before and before[2]) and not bool(after and after[2])
        changed.append(dict(game=key[0], frame=key[1], truth_index=key[2], box=box, role=role,
                            reference_team=None if label is None else label["team"], before=before, after=after))
    return dict(total=sum(result.values(), Counter()), per_game=result, rows=changed)


def replay(det, crops, original, extra_path, policy, out, frozen=None):
    cv2.setNumThreads(4)
    truth, base, grouped, extra, old_cutoff, metadata = prepared(det, crops, original, extra_path, policy)
    alignment = locked_alignment(base, truth)
    old_map = score_mapping(base, truth, alignment)
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "baseline.json", score(base, truth))
    results = []
    locked = read_json(frozen) if frozen else None
    if bool(locked) != (original.stem == "final"):
        raise ValueError("Final replay requires a frozen selection and trials use development or calibration")
    if locked and (locked["policy_sha256"] != digest(policy) or
                   locked["crop_archive_sha256"] != digest(crops) or
                   locked["original_manifest_sha256"] != metadata["original_manifest_sha256"]):
        raise ValueError("Final replay differs from the frozen detector and policy")
    trials = ([locked["candidate"]] if locked else
              [dict(mode=mode, confidence=confidence, role_threshold=threshold)
               for mode in extra for confidence in CONFIDENCE for threshold in (old_cutoff, *ROLE_SCORE)])
    geometry_key = None
    for trial in trials:
        key = trial["mode"], trial["confidence"]
        if geometry_key != key:
            geometry_rows = expanded_rows(truth, grouped, extra[key[0]], key[1], 0.)
            geometry_key = key
        candidate = [
            dict(row, team="AMBIGUOUS") if row.get("guard_score", 1.) < trial["role_threshold"] else row
            for row in geometry_rows
        ]
        counts = paired_counts(truth, old_map, score_mapping(candidate, truth, alignment))
        record = dict(trial, paired=counts["total"], per_game=counts["per_game"])
        results.append(record)
        if locked:
            dump(out / "changed_rows.json", counts["rows"])
            dump(out / "candidate.json", score(candidate, truth))
            print(record["paired"], flush=True)
    dump(out / "trials.json", dict(split=original.stem, cache_sha256=digest(original), proposal_sha256=metadata["candidate_rows_sha256"],
                                  input_manifest_sha256=metadata["original_manifest_sha256"],
                                  policy_sha256=digest(policy), crop_archive_sha256=digest(crops), trials=results))


def choose(dev_path, cal_path, out, mode=None):
    dev, cal = read_json(dev_path), read_json(cal_path)
    if (dev["split"], cal["split"]) != ("development", "calibration"):
        raise ValueError("Select on development and calibration only")
    for key in ("input_manifest_sha256", "policy_sha256", "crop_archive_sha256"):
        if dev[key] != cal[key]:
            raise ValueError("Development and calibration provenance do not match")
    keys = ("mode", "confidence", "role_threshold")
    dev_by = {tuple(r[k] for k in keys): r["paired"] for r in dev["trials"]}
    eligible = []
    for r in cal["trials"]:
        if mode is not None and r["mode"] != mode:
            continue
        d, c = dev_by[tuple(r[k] for k in keys)], r["paired"]
        if any(s.get("correct_lost", 0) or s.get("player_matches_lost", 0) or s.get("player_assignments_lost", 0)
               or s.get("referee_assignments_added", 0) for s in (d, c)):
            continue
        if c.get("correct_gained", 0):
            eligible.append((r, d, c))
    if not eligible:
        print("No expansion retained every correct player and matched player observation without adding referee assignments.")
        return
    best, dev_scores, cal_scores = min(eligible, key=lambda v: (
        -v[2]["correct_gained"], -v[1].get("correct_gained", 0), -v[2].get("player_matches_gained", 0),
        v[0]["mode"], -v[0]["confidence"], -v[0]["role_threshold"]))
    locked = dict(original_manifest_sha256=dev["input_manifest_sha256"], policy_sha256=dev["policy_sha256"],
                  crop_archive_sha256=dev["crop_archive_sha256"], development_sha256=digest(dev_path),
                  calibration_sha256=digest(cal_path), candidate={k: best[k] for k in keys},
                  development=dev_scores, calibration=cal_scores)
    dump(out, locked)
    print(locked["candidate"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    command = commands.add_parser("replay")
    for name in ("detection", "team_crops", "cache", "expansion", "policy", "out"):
        command.add_argument(name, type=Path)
    command.add_argument("--frozen", type=Path)
    command = commands.add_parser("choose")
    for name in ("development", "calibration", "out"):
        command.add_argument(name, type=Path)
    command.add_argument("--mode")
    args = cli.parse_args()
    if args.action == "choose":
        choose(args.development, args.calibration, args.out, args.mode)
    else:
        replay(args.detection, args.team_crops, args.cache, args.expansion, args.policy, args.out, args.frozen)
