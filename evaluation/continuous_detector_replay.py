"""Compare weak YOLOX proposals on a continuous, box-annotated interval."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from adapters.association import associate_players
from adapters.base_tracker import Observation
from adapters.player_proposals import infer, suppress
from adapters.video import iter_frames
from adapters.yolox import SHA256, _network
from evaluation.role_detector_expansion import additions
from evaluation.team_cache import digest
from evaluation.team_statistics import match
from scripts.team_run import dump


STRONG = .50
WEAK = .25
POLICIES = ("full", "continue_weak", "start_weak")


def frames(path, first, last):
    for frame in iter_frames(path):
        if frame.frame_id > last:
            break
        if frame.frame_id >= first:
            yield frame


def cache_proposals(video, first, last, out):
    cv2.setNumThreads(4)
    net = _network()
    rows = []
    for frame in frames(video, first, last):
        rgb = np.asarray(frame.image)
        raw = infer(net, rgb, (0, 0, *frame.image.size))
        full = suppress(raw[raw[:, 4] >= STRONG])
        weak = additions(raw[(raw[:, 4] >= WEAK) & (raw[:, 4] < STRONG)],
                         [{"box": row[:4]} for row in full], WEAK)
        rows.append(dict(frame=frame.frame_id, timestamp_s=frame.timestamp_s, full=full, weak=weak))
    if [r["frame"] for r in rows] != list(range(first, last + 1)):
        raise ValueError("Incomplete interval")
    dump(out, dict(video_sha256=digest(video), detector_sha256=SHA256, first=first, last=last, proposals=rows))


def references(labels, first, last):
    by_frame = defaultdict(list)
    with labels.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            frame = int(row["frame_id"])
            if first <= frame <= last and row["visibility"] in ("visible", "partial"):
                by_frame[frame].append(dict(subject=row["subject"], uncertainty=row["uncertainty"],
                                            box=[float(row[k]) for k in ("x1", "y1", "x2", "y2")]))
    if not by_frame:
        raise ValueError("No scored reference boxes in this interval")
    return by_frame


def tracked_frames(video, cached, policy, metrics=None):
    def inputs():
        for frame, row in zip(frames(video, cached["first"], cached["last"]), cached["proposals"], strict=True):
            if frame.frame_id != row["frame"] or frame.timestamp_s != row["timestamp_s"]:
                raise ValueError("Proposal cache timestamps differ from video")
            proposals = row["full"] if policy == "full" else row["full"] + row["weak"]
            yield frame, [Observation("clip", frame.frame_id, frame.timestamp_s, "player", p[:4], "yolox",
                                      confidence=p[4]) for p in proposals]

    return associate_players(inputs(), person_score=WEAK if policy == "start_weak" else STRONG,
                             kit_min_score=STRONG, appearance=True, metrics=metrics)


def run_policy(video, cached, truth, policy):
    metrics, frames_out = {}, {}
    tracks = Counter()
    start = perf_counter()
    for frame, rows in tracked_frames(video, cached, policy, metrics):
        frames_out[frame.frame_id] = [dict(box=r.bbox_xyxy, track=r.temp_track_id, confidence=r.confidence) for r in rows]
        tracks.update(r.temp_track_id for r in rows)
    elapsed = perf_counter() - start
    matches, last_seen = [], {}
    people = defaultdict(Counter)
    track_subjects = defaultdict(set)
    for frame, labels in sorted(truth.items()):
        for label, proposal, overlap in match(labels, frames_out[frame]):
            if label is None:
                continue
            name = label["subject"]
            track = proposal["track"] if proposal is not None else None
            previous = last_seen.get(name)
            people[name]["references"] += 1
            people[name]["matched"] += track is not None
            if track is not None:
                people[name]["id_changes_between_matches"] += previous is not None and previous != track
                last_seen[name] = track
                track_subjects[track].add(name)
            matches.append(dict(frame=frame, subject=name, track=track, iou=overlap,
                                confidence=proposal["confidence"] if proposal else None))
    report = dict(frames=len(frames_out), tracker_rows=sum(tracks.values()), distinct_tracks=len(tracks),
                  single_observation_tracks=sum(n == 1 for n in tracks.values()),
                  tracks_linked_to_multiple_labeled_subjects=sum(len(group) > 1 for group in track_subjects.values()),
                  total=dict(sum(people.values(), Counter())), by_subject=people, association=metrics)
    return report, matches, elapsed


def replay(video, cache, labels, out):
    cv2.setNumThreads(4)
    cached = json.loads(cache.read_text(encoding="utf8"))
    if cached["video_sha256"] != digest(video) or cached["detector_sha256"] != SHA256:
        raise ValueError("Proposal cache provenance mismatch")
    truth = references(labels, cached["first"], cached["last"])
    reports, pairs, costs = {}, {}, {}
    for policy in POLICIES:
        reports[policy], pairs[policy], costs[policy] = run_policy(video, cached, truth, policy)
    before = {(r["frame"], r["subject"]): r for r in pairs["full"]}
    differences = {}
    for policy, pair in pairs.items():
        current = {(r["frame"], r["subject"]): r for r in pair}
        if set(current) != set(before):
            raise ValueError("Policies scored different observations")
        differences[policy] = dict(new_matches=sum(a["track"] is None and current[k]["track"] is not None for k, a in before.items()),
                                   lost_matches=sum(a["track"] is not None and current[k]["track"] is None for k, a in before.items()))
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "results.json", dict(cache_sha256=digest(cache), labels_sha256=digest(labels), results=reports,
                                    paired=differences))
    dump(out / "matches.json", pairs)
    dump(out / "timings.json", dict(decode_associate_seconds=costs))
    print({policy: dict(report["total"], **differences[policy], tracks=report["distinct_tracks"])
           for policy, report in reports.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("cache")
    prepare.add_argument("video", type=Path)
    prepare.add_argument("first", type=int)
    prepare.add_argument("last", type=int)
    prepare.add_argument("out", type=Path)
    score = sub.add_parser("replay")
    for name in ("video", "cache", "labels", "out"):
        score.add_argument(name, type=Path)
    args = cli.parse_args()
    if args.command == "cache":
        cache_proposals(args.video, args.first, args.last, args.out)
    else:
        replay(args.video, args.cache, args.labels, args.out)
