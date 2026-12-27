"""Check frozen role policies on external COCO boxes and native detector proposals."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image

from adapters.active_player import cues
from adapters.player_cues import MotionSupport
from adapters.video import VideoFrame
from adapters.yolox import SHA256, detect_frames
from evaluation.continuous_role_replay import decisions, summarize
from evaluation.role_detector_cache import match_detections
from evaluation.role_detector_replay import read_json
from evaluation.team_cache import digest
from identification.role_classifier import role_features
from identification.role_forest import load_forest
from identification.role_texture import texture_features
from scripts.team_run import dump


PLAYER_CLASSES = {"player", "player-in-possession", "player-jump-shot", "player-layup-dunk", "player-shot-block"}


def load_references(path):
    dataset = read_json(path)
    categories = {r["id"]: r["name"] for r in dataset["categories"]}
    size = {r["id"]: (r["width"], r["height"]) for r in dataset["images"]}
    references = defaultdict(list)
    for entry in dataset["annotations"]:
        category = categories[entry["category_id"]]
        if category not in PLAYER_CLASSES | {"referee"}:
            continue
        if entry.get("iscrowd"):
            raise ValueError("Unexpected crowd role annotation")
        width, height = size[entry["image_id"]]
        x, y, w, h = entry["bbox"]
        box = [max(0., x), max(0., y), min(width, x + w), min(height, y + h)]
        if not np.isfinite(box).all() or box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("Invalid role annotation box")
        references[entry["image_id"]].append(dict(role="player" if category in PLAYER_CLASSES else "referee", box=box))
    return dataset["images"], references


def game_name(name):
    match = re.match(r"^(.+?-game-\d+)-q\d+-", name)
    if match is None:
        raise ValueError("Source game is missing from image file name")
    return match[1]


def run(coco, policy_path, out, *, threads=4):
    cv2.setNumThreads(threads)
    annotation_path = coco / "_annotations.coco.json"
    images, references = load_references(annotation_path)
    policy = read_json(policy_path)
    forest = load_forest(policy["detector_referee_guard"]["forest"])
    observed, features, texture = defaultdict(list), defaultdict(list), defaultdict(list)
    misses, sources = defaultdict(Counter), {}
    games = Counter()
    frame_info = {}

    def frames():
        for index, meta in enumerate(images):
            name = meta["file_name"]
            if Path(name).name != name or name in sources:
                raise ValueError("Invalid COCO image location")
            game = game_name(name)
            games[game] += 1
            path = coco / name
            with Image.open(path) as source:
                image = source.convert("RGB")
            if image.size != (meta["width"], meta["height"]):
                raise ValueError("Native size differs from the annotation")
            sources[name] = digest(path)
            frame_info[index] = game, name, references[meta["id"]]
            yield VideoFrame(index, float(index), image)

    for frame, proposals in detect_frames(frames(), "public-coco"):
        game, name, truth = frame_info.pop(frame.frame_id)
        people = [row for row in proposals if row.label == "player"]
        linked = match_detections(truth, [dict(box=row.bbox_xyxy) for row in people])
        matches = {x["truth_index"] for x in linked}
        misses[game].update(row["role"] for i, row in enumerate(truth) if i not in matches)
        cues_by_box = cues(frame.image, frame.image.size, people, frame.timestamp_s, MotionSupport())
        rgb = np.asarray(frame.image)
        for row, signal, link in zip(people, cues_by_box, linked, strict=True):
            association = link["truth_index"]
            role = truth[association]["role"] if association is not None else "unknown"
            features[game].append(role_features(rgb, row.bbox_xyxy, signal))
            texture[game].append(texture_features(rgb, row.bbox_xyxy))
            observed[game].append(dict(image=name, frame=frame.frame_id, proposal=len(observed[game]),
                                       box=row.bbox_xyxy, player=role == "player", referee=role == "referee",
                                       has_motion=False, reference_index=association, iou=link["iou"]))
    if frame_info or len(sources) != len(images):
        raise ValueError("Incomplete detector replay")
    results, changed = {}, {}
    total = defaultdict(Counter)
    for game in sorted(games):
        rows = observed[game]
        if rows:
            incumbent, guarded, scores = decisions(policy, forest, np.asarray(features[game]), np.asarray(texture[game]))
        else:
            incumbent = guarded = scores = []
        results[game], changed[game] = summarize(rows, incumbent, guarded, scores)
        results[game]["frames"] = games[game]
        for role, counts in results[game]["counts"].items():
            total[role].update(counts)
        for role, count in misses[game].items():
            total[role]["missed_by_detector"] += count
        results[game]["missed_by_detector"] = misses[game]
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "frozen.json", dict(annotations_sha256=digest(annotation_path), sources=sources,
                                  policy_sha256=digest(policy_path), detector_sha256=SHA256, frames=len(images)))
    dump(out / "results.json", dict(frozen_sha256=digest(out / "frozen.json"), total=total, per_game=results))
    dump(out / "changed_rows.json", changed)
    print(dict(total), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("coco", "policy", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.coco, args.policy, args.out)
