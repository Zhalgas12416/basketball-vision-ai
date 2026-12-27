"""Freeze native E-BARD YOLOX proposals and score cues without track history."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np

from adapters.active_player import cues
from adapters.base_tracker import Observation
from adapters.player_cues import MotionSupport
from adapters.video import VideoFrame
from adapters.yolox import SHA256, detect_frames
from configs import config
from evaluation.role_ebard import REVISION, SOURCE, frames_from_archive, read_frame
from evaluation.role_gate_validation import split_games
from evaluation.team_cache import digest
from evaluation.team_statistics import match
from identification.role_classifier import role_features
from scripts.team_run import dump


MATCH_IOU = .50
SPLITS = ("development", "calibration", "final")


@dataclass(frozen=True)
class Split:
    games: list[str]
    excluded_frames: dict[str, list[int]]

    def frames(self, archive):
        frames = frames_from_archive(archive, set(self.games), self.excluded_frames)
        if {game for game, _ in frames} != set(self.games):
            raise ValueError("Detection archive does not cover the frozen split")
        return frames


def match_detections(truth, detections):
    refs = [dict(row, index=i) for i, row in enumerate(truth)]
    proposals = [dict(row, index=i) for i, row in enumerate(detections)]
    matched = {}
    for ref, proposal, overlap in match(refs, proposals, MATCH_IOU):
        if proposal is not None:
            matched[proposal["index"]] = (ref["index"] if ref is not None else None, overlap)
    return [dict(row, truth_index=matched[i][0], iou=matched[i][1])
            for i, row in enumerate(detections)]


def infer(archive, split, write):
    invalid = Counter()
    counts = Counter()
    detect_s = 0.
    frames = split.frames(archive)
    pending = []

    def images():
        for (game, frame), path in frames.items():
            image, truth = read_frame(archive, path, invalid)
            pending.append((game, frame, image.size, truth, perf_counter()))
            yield VideoFrame(frame, 0., image)

    for _, proposals in detect_frames(images(), "ebard"):
        game, frame, size, truth, start = pending.pop()
        detect_s += perf_counter() - start
        detections = [dict(box=row.bbox_xyxy, confidence=row.confidence) for row in proposals
                      if row.label == "player"]
        truth = [dict(role=role, box=box) for role, box in truth]
        matched = match_detections(truth, detections)
        counts.update(row["role"] for row in truth)
        counts["frames"] += 1
        counts["proposals"] += len(detections)
        counts["frames_without_proposals"] += not detections
        for row in matched:
            index = row["truth_index"]
            counts["unmatched_proposals" if index is None else "matched_" + truth[index]["role"]] += 1
        write(dict(game=game, frame=frame, size=size, truth=truth, detections=matched))

    if pending or counts["frames"] != len(frames):
        raise ValueError("Detector did not yield exactly one record per frame")
    return dict(counts=dict(counts), invalid_boxes=dict(invalid),
                detector_ms_per_frame=1000 * detect_s / len(frames))


def write_rows(path, collect):
    with TemporaryDirectory(dir=path.parent) as directory:
        partial = Path(directory) / path.name
        with partial.open("x", encoding="utf8", newline="\n") as handle:
            result = collect(lambda row: handle.write(json.dumps(row, allow_nan=False) + "\n"))
        partial.replace(path)
    return result


def run(archive_path, cohort_path, out, selected, action):
    cv2.setNumThreads(4)
    out.mkdir(parents=True, exist_ok=True)
    cohort = json.loads(cohort_path.read_text(encoding="utf8"))
    archive_sha256 = digest(archive_path)
    with ZipFile(archive_path) as archive:
        splits = split_games(archive, cohort["games"])
        manifest = dict(games=splits, archive_sha256=archive_sha256, cohort_sha256=digest(cohort_path),
                        excluded_calibration_frames=cohort["calibration_frames"], source=SOURCE,
                        revision=REVISION, detector_sha256=SHA256, match_iou=MATCH_IOU,
                        person_threshold=config.PERSON_MIN_SCORE, nms_iou=config.NMS_IOU,
                        cv2_version=cv2.__version__, detector="OpenCV Zoo YOLOX-S, CPU, full frame",
                        cpu_threads=cv2.getNumThreads())
        manifest_path = out / "manifest.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf8")) != manifest:
                raise ValueError("Existing cache uses a different frozen manifest")
        else:
            dump(manifest_path, manifest)
        for name in selected:
            split = Split(splits[name], cohort["calibration_frames"] if name == "development" else {})
            raw = out / f"{name}-proposals.jsonl"
            if action == "infer":
                stats = write_rows(raw, lambda write: infer(archive, split, write))
                dump(out / f"{name}-proposals-meta.json",
                     dict(stats, sha256=digest(raw), manifest_sha256=digest(manifest_path)))
                print(name, stats, flush=True)
            else:
                enrich(archive, split, raw, out, name, manifest_path)


def enrich(archive, split, raw, out, name, manifest_path):
    from identification.role_texture import TEXTURE_FEATURE_NAMES, texture_features

    meta = json.loads((out / f"{name}-proposals-meta.json").read_text(encoding="utf8"))
    if meta["sha256"] != digest(raw) or meta["manifest_sha256"] != digest(manifest_path):
        raise ValueError("Proposal cache failed checksum verification")
    frames = split.frames(archive)

    def compute(write):
        cues_s = texture_s = 0.
        boxes = 0
        with raw.open(encoding="utf8") as handle:
            for line, key in zip(handle, frames, strict=True):
                record = json.loads(line)
                game, frame = key
                if (record["game"], record["frame"]) != key:
                    raise ValueError("Proposal cache has an unexpected frame")
                image, _ = read_frame(archive, frames[key], Counter())
                start = perf_counter()
                people = [Observation(game, frame, 0., "player", row["box"], "yolox",
                                      confidence=row["confidence"], temp_track_id=str(i))
                          for i, row in enumerate(record["detections"])]
                signals = cues(image, image.size, people, 0., MotionSupport())
                rgb = np.asarray(image)
                for row, signal in zip(record["detections"], signals, strict=True):
                    row["features"] = role_features(rgb, row["box"], signal).tolist()
                cues_s += perf_counter() - start
                start = perf_counter()
                for row in record["detections"]:
                    row["texture"] = texture_features(rgb, row["box"]).tolist()
                texture_s += perf_counter() - start
                boxes += len(people)
                write(record)
        return dict(frames=len(frames), boxes=boxes, texture_features=list(TEXTURE_FEATURE_NAMES),
                    role_features_ms_per_frame=1000*cues_s/len(frames),
                    texture_ms_per_frame=1000*texture_s/len(frames))

    output = out / f"{name}.jsonl"
    stats = write_rows(output, compute)
    dump(out / f"{name}-meta.json", dict(stats, sha256=digest(output), proposals_sha256=digest(raw)))
    print(name, stats, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("infer", "features"))
    cli.add_argument("archive", type=Path)
    cli.add_argument("--cohort", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    args = cli.parse_args()
    run(args.archive, args.cohort, args.out, args.splits, args.action)
