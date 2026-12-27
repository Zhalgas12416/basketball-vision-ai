"""Score frozen role gates on native continuous tracks and existing references."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from adapters.active_player import cues
from adapters.player_cues import MotionSupport
from adapters.track_cache import read_tracks
from evaluation.continuous_detector_replay import frames, references
from evaluation.role_detector_replay import read_json
from evaluation.team_cache import digest
from evaluation.team_statistics import match
from identification.role_classifier import role_features, score_role
from identification.role_forest import forest_score, load_forest
from identification.role_texture import texture_features
from scripts.team_data import records
from scripts.team_run import dump


def observations(run, first, last):
    identities = {}
    for row in records(run / "identities.csv"):
        frame = int(row["frame_id"])
        if first <= frame <= last:
            key = frame, row["player_id"]
            if key in identities:
                raise ValueError("Duplicate physical identity on a frame")
            identities[key] = row
    people = defaultdict(list)
    for row in read_tracks(run / "tracks.parquet"):
        if row.label != "player" or not first <= row.frame_id <= last:
            continue
        identity = identities.pop((row.frame_id, row.temp_track_id))
        if abs(float(identity["timestamp_s"]) - row.timestamp_s) > 1e-6:
            raise ValueError("Identity timestamps differ from cached tracks")
        people[row.frame_id].append(replace(row, temp_track_id=identity["temp_track_id"]))
    if identities or not people:
        raise ValueError("Incomplete track and identity join")
    return people


def role_intervals(path, clip):
    known = defaultdict(list)
    for row in records(path):
        first, last = int(row["first"]), int(row["last"])
        if row["clip_id"] != clip or row["role"] != "referee" or first > last:
            raise ValueError("Unexpected role interval")
        known[row["temp_track_id"]].append((first, last))
    return known


def native_rows(video, people, refs, intervals, first, last):
    motion = MotionSupport()
    missing = Counter()
    features, static_features, texture, rows = [], [], [], []
    frame_count = 0
    for frame in frames(video, first, last):
        frame_count += 1
        batch = people.get(frame.frame_id, [])
        if any(abs(row.timestamp_s - frame.timestamp_s) > 1e-6 for row in batch):
            raise ValueError("Video timestamps differ from cached tracks")
        labels = refs.get(frame.frame_id, [])
        boxes = [dict(box=row.bbox_xyxy, index=i) for i, row in enumerate(batch)]
        matched = {}
        for label, proposal, _ in match(labels, boxes):
            if label and proposal:
                matched[proposal["index"]] = label["subject"]
            elif label:
                missing[label["subject"]] += 1
        signals = cues(frame.image, frame.image.size, batch, frame.timestamp_s, motion)
        rgb = np.asarray(frame.image)
        for i, (row, signal) in enumerate(zip(batch, signals, strict=True)):
            player = matched.get(i)
            referee = any(a <= frame.frame_id <= b for a, b in intervals.get(row.temp_track_id, ()))
            if referee and player:
                raise ValueError(f"Player label conflicts with referee interval on frame {frame.frame_id}")
            features.append(role_features(rgb, row.bbox_xyxy, signal))
            static_features.append(role_features(rgb, row.bbox_xyxy, dict(signal, motion=None)))
            texture.append(texture_features(rgb, row.bbox_xyxy))
            rows.append(dict(frame=frame.frame_id, timestamp_s=frame.timestamp_s, track=row.temp_track_id,
                             box=row.bbox_xyxy, player=player, referee=referee, has_motion=signal["motion"] is not None))
    if frame_count != last - first + 1:
        raise ValueError("Incomplete continuous interval")
    return rows, np.asarray(features), np.asarray(static_features), np.asarray(texture), missing


def decisions(cfg, forest, x, texture):
    combined = score_role(cfg["role_model"], x)
    referee_model = cfg["assignment_role_gate"]
    guard = cfg["detector_referee_guard"]
    incumbent = ((combined >= cfg["policy"]["role_threshold"]) &
                 (score_role(referee_model["model"], x) >= referee_model["threshold"]))
    score = forest_score(forest, np.c_[x, texture])
    return incumbent, incumbent & (score >= guard["threshold"]), score


def summarize(rows, incumbent, guarded, scores):
    totals = defaultdict(Counter)
    changes = []
    accepted_scores = defaultdict(list)
    for row, before, after, score in zip(rows, incumbent, guarded, scores, strict=True):
        kind = "player" if row["player"] else "referee" if row["referee"] else "unknown"
        group = totals[kind]
        group["observed"] += 1
        group["incumbent_accepted"] += bool(before)
        group["guard_accepted"] += bool(after)
        group["has_motion"] += row["has_motion"]
        if before:
            accepted_scores[kind].append(float(score))
        if before != after:
            changes.append(dict(row, role=kind, incumbent_accepted=bool(before), guard_accepted=bool(after),
                                guard_score=float(score)))
    quantiles = {role: np.quantile(scores, [0., .1, .5, .9, 1.]).tolist()
                 for role, scores in accepted_scores.items()}
    return dict(counts=totals, guard_score_quantiles_given_incumbent=quantiles), changes


def replay(video, run, roles, labels, policy_path, first, last, out):
    people = observations(run, first, last)
    clip = next(row.clip_id for batch in people.values() for row in batch)
    intervals = role_intervals(roles, clip)
    refs = references(labels, first, last)
    cfg = read_json(policy_path)
    forest = load_forest(cfg["detector_referee_guard"]["forest"])
    rows, temporal, static, texture, missing = native_rows(video, people, refs, intervals, first, last)
    reports, changed, evaluated = {}, {}, {}
    for name, x in (("with_motion", temporal), ("without_motion", static)):
        incumbent, guarded, scores = decisions(cfg, forest, x, texture)
        reports[name], changed[name] = summarize(rows, incumbent, guarded, scores)
        evaluated[name] = incumbent, guarded, scores
    temporal_decisions = evaluated["with_motion"]
    static_decisions = evaluated["without_motion"]
    motion_changes = {
        field: int(np.count_nonzero(before != after))
        for field, before, after in zip(("incumbent", "guard", "guard_score"),
                                        temporal_decisions, static_decisions, strict=True)
    }
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "results.json", dict(video_sha256=digest(video), role_sha256=digest(roles),
                                    labels_sha256=digest(labels), tracks_sha256=digest(run / "tracks.parquet"),
                                    identity_sha256=digest(run / "identities.csv"), policy_sha256=digest(policy_path),
                                    first=first, last=last, player_reference_misses=missing,
                                    with_vs_without_motion_changed=motion_changes, reports=reports))
    dump(out / "changed_rows.json", changed)
    print(reports, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "run", "roles", "labels", "policy"):
        parser.add_argument(name, type=Path)
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    replay(args.video, args.run, args.roles, args.labels, args.policy, args.first, args.last, args.out)
