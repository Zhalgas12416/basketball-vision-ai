"""Measure team grouping and role contamination on the same frozen YOLOX proposals."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from evaluation.role_detector_replay import read_json, verify_cache
from evaluation.role_ebard import frames_from_archive, read_frame
from evaluation.team_cache import digest
from evaluation.team_detector_labels import MAX_ERROR, MAX_SIDE_DIFFERENCE, MIN_GAP, frame_labels
from evaluation.team_ebard import manifest
from identification.foreground_features import extract as foreground
from identification.role_classifier import score_role
from identification.role_forest import forest_score, load_forest
from identification.team_policy import abstain_team_assignments, predict_rows
from identification.uniform_features import extract, swatch
from scripts.team_run import dump


TEAMS = ("A", "B")


def chronological_records(source, paths):
    if [(item["game"], item["frame"]) for item in source] != list(paths):
        raise ValueError("Unexpected frame order in the proposals cache")
    return sorted(source, key=lambda item: (item["game"], item["frame"]))


def collect(detection, crops, path, settings):
    cohort = read_json(path.parent / "manifest.json")
    games, labels = manifest(crops)
    with path.open(encoding="utf8") as stream:
        source = [json.loads(line) for line in stream]
    selected = {item["game"] for item in source}
    calibration = cohort["excluded_calibration_frames"] if path.stem == "development" else {}
    paths = frames_from_archive(detection, selected, calibration)
    source = chronological_records(source, paths)
    if selected != set(settings["games"]):
        raise ValueError("Proposal cache does not cover the frozen games")
    rows, truth_rows, role_features, texture = [], {}, [], []
    join_counts = defaultdict(Counter)
    calibration_frames = defaultdict(list)
    per_game_frame_number = Counter()
    invalid = Counter()
    for item in source:
        key = game, frame = item["game"], item["frame"]
        image, truth = read_frame(detection, paths[key], invalid)
        cache_truth = [(entry["role"], tuple(entry["box"])) for entry in item["truth"]]
        if cache_truth != truth or tuple(item["size"]) != image.size:
            raise ValueError("Proposal cache references differ from native annotations")
        team_labels, counts = frame_labels(crops, games, labels, game, frame, image, truth)
        join_counts[game].update(counts)
        index = per_game_frame_number[game]
        per_game_frame_number[game] += 1
        if index < settings["calibration_frames"]:
            calibration_frames[game].append(frame)
        else:
            join_counts[game]["scored_joined_players"] += len(team_labels)
            truth_rows[key] = [(role, box, team_labels.get(i)) for i, (role, box) in enumerate(truth)]
        rgb = np.asarray(image)
        for proposal_index, proposal in enumerate(item["detections"]):
            box = proposal["box"]
            rows.append(dict(clip_id=game, frame_id=frame, timestamp_s=float(index), box=box,
                             temp_track_id=f"{frame}/{proposal_index}", calibration=index < settings["calibration_frames"],
                             active=True,
                             vectors={("adaptive", "hsv"): extract(rgb, box, region="adaptive"),
                                      ("core_shorts", "hsv"): foreground(rgb, box, variant="core_shorts")},
                             rgb=swatch(rgb, box), truth_index=proposal["truth_index"]))
            role_features.append(proposal["features"])
            texture.append(proposal["texture"])
    return rows, truth_rows, np.asarray(role_features), np.asarray(texture), join_counts, calibration_frames, invalid


def score(rows, truth):
    people = defaultdict(list)
    matched = defaultdict(set)
    for row in rows:
        key = row["clip_id"], row["frame_id"]
        if key not in truth:
            continue
        accepted = row["team"] in TEAMS
        i = row["truth_index"]
        if i is None:
            people[key[0]].append(dict(role="unmatched_proposal", accepted=accepted, matched=True))
        else:
            if i in matched[key]:
                raise ValueError("Duplicate reference match")
            matched[key].add(i)
            role, _, team = truth[key][i]
            people[key[0]].append(dict(role=role, ref_team=None if team is None else team["team"],
                                      accepted=accepted, matched=True, prediction=row["team"]))
    for key, labels in truth.items():
        people[key[0]].extend(dict(role=role, ref_team=None if team is None else team["team"],
                                   accepted=False, matched=False, prediction=None)
                              for i, (role, _, team) in enumerate(labels) if i not in matched[key])
    summaries = {}
    for game, records in sorted(people.items()):
        players = [r for r in records if r["role"] == "player"]
        labeled = [r for r in players if r["ref_team"] in TEAMS]
        refs = [r for r in records if r["role"] == "referee"]
        unmatched = [r for r in records if r["role"] == "unmatched_proposal"]
        correct = sum(r["ref_team"] == r["prediction"] for r in labeled)
        assigned = sum(r["accepted"] for r in labeled)
        summaries[game] = dict(
            annotated_players=len(players), matched_players=sum(r["matched"] for r in players),
            assigned_players=sum(r["accepted"] for r in players),
            team_labeled=len(labeled), team_matched=sum(r["matched"] for r in labeled),
            team_assigned=assigned, fixed_correct=correct, aligned_correct=max(correct, assigned - correct),
            referees=len(refs), matched_referees=sum(r["matched"] for r in refs),
            assigned_referees=sum(r["accepted"] for r in refs),
            unmatched_proposals=len(unmatched), assigned_unmatched=sum(r["accepted"] for r in unmatched),
            initialized=int(any(r["clip_id"] == game and r["prototypes"] is not None for r in rows)),
        )
    return dict(per_game=summaries, total=dict(sum((Counter(v) for v in summaries.values()), Counter())))


def compare(before, after, truth):
    counts = Counter()
    changed = []
    identity = ("clip_id", "frame_id", "temp_track_id", "box", "truth_index", "calibration")
    for a, b in zip(before, after, strict=True):
        if any(a[k] != b[k] for k in identity):
            raise ValueError("Comparison changed the frozen proposal")
        if a["team"] == b["team"]:
            continue
        key = a["clip_id"], a["frame_id"]
        if key not in truth:
            continue
        match_index = a["truth_index"]
        role, _, team = truth[key][match_index] if match_index is not None else ("unmatched_proposal", None, None)
        counts[f"changed_{role}"] += 1
        changed.append(dict({k: a[k] for k in identity}, role=role, reference_team=None if team is None else team["team"],
                            before=a["team"], after=b["team"]))
    return dict(counts=counts, rows=changed)


def run(det_archive, crop_archive, path, policy_path, out):
    cv2.setNumThreads(4)
    manifest_sha, games = verify_cache(path, path.stem)
    if digest(det_archive) != read_json(path.parent / "manifest.json")["archive_sha256"]:
        raise ValueError("Detection archive differs from the proposal cache")
    cfg = read_json(policy_path)
    original = cfg["policy"]
    guard = cfg["detector_referee_guard"]
    referee = cfg["assignment_role_gate"]
    plan = dict(game_split=path.stem, games=sorted(games), calibration_frames=2,
                frame_order="numeric source frame number within game",
                cache_manifest_sha256=manifest_sha, proposal_feature_sha256=digest(path),
                team_archive_sha256=digest(crop_archive), policy_sha256=digest(policy_path),
                join=dict(max_rgb_error=MAX_ERROR, minimum_error_gap=MIN_GAP, max_side_difference=MAX_SIDE_DIFFERENCE))
    out.mkdir(exist_ok=False, parents=True)
    dump(out / "frozen.json", plan)
    with ZipFile(det_archive) as detection, ZipFile(crop_archive) as crops:
        rows, truth, x, texture, coverage, anchors, invalid = collect(detection, crops, path, plan)
    combined = score_role(cfg["role_model"], x)
    ref_scores = score_role(referee["model"], x)
    guard_scores = forest_score(load_forest(guard["forest"]), np.c_[x, texture])
    # Frame-local IDs avoid treating sampled observations as verified track continuations.
    core = predict_rows(rows, original, combined)
    control = predict_rows(rows, dict(original, feature="adaptive", method="gmm"), combined)
    incumbent = abstain_team_assignments(rows, core, ref_scores, referee["threshold"])
    guarded = abstain_team_assignments(rows, incumbent, guard_scores, guard["threshold"])
    delayed = predict_rows(rows, dict(original, retry_calibration=True), combined)
    delayed = abstain_team_assignments(rows, delayed, ref_scores, referee["threshold"])
    delayed = abstain_team_assignments(rows, delayed, guard_scores, guard["threshold"])
    policies = dict(adaptive_gmm=control, core_supported=core, referee_gate=incumbent,
                    detector_guard=guarded, detector_guard_retry=delayed)
    results = {name: score(predictions, truth) for name, predictions in policies.items()}
    changes = dict(detector_guard=compare(incumbent, guarded, truth), calibration_retry=compare(guarded, delayed, truth))
    dump(out / "results.json", dict(frozen_sha256=digest(out / "frozen.json"), join_per_game=coverage,
                                   invalid_annotations=invalid, calibration_frame_ids=anchors, results=results))
    dump(out / "changed_rows.json", changes)
    for name, result in results.items():
        print(name, result["total"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("detection", "team_crops", "cache", "policy", "out"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    run(args.detection, args.team_crops, args.cache, args.policy, args.out)
