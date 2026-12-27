"""Cache alternative detections on the same native frames as frozen YOLOX."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np

from adapters import yolox
from adapters.multiscale import _regions, _view
from adapters.player_proposals import suppress
from adapters.player_recovery import iou
from configs import config
from evaluation.role_detector_cache import match_detections, write_rows
from evaluation.role_detector_replay import read_json, verify_cache
from evaluation.role_ebard import frames_from_archive, read_frame
from evaluation.team_cache import digest
from scripts.team_run import dump


MIN_SCORE = .25
BASE_OVERLAP = .35
MODES = ("lower_score", "halves", "tiles")


def additions(proposals, original, threshold, overlap=BASE_OVERLAP):
    """Keep the original boxes and suppress proposed duplicates before appending."""
    candidates = [p for p in proposals if p[4] >= threshold and all(iou(p[:4], old["box"]) < overlap for old in original)]
    return suppress(np.asarray(candidates))


def collect(path, archive_path, modes, out):
    cv2.setNumThreads(4)
    manifest_hash, games = verify_cache(path, path.stem)
    baseline = read_json(path.parent / "manifest.json")
    if digest(archive_path) != baseline["archive_sha256"]:
        raise ValueError("Archive differs from the frozen detector inputs")
    net = yolox._network()
    time = Counter()
    count = Counter()
    with ZipFile(archive_path) as archive:
        excluded = baseline["excluded_calibration_frames"] if path.stem == "development" else {}
        frames = frames_from_archive(archive, games, excluded)
        def scan(write):
            with path.open(encoding="utf8") as cached:
                for line, key in zip(cached, frames, strict=True):
                    item = json.loads(line)
                    if (item["game"], item["frame"]) != key:
                        raise ValueError("Cached frames differ from the frozen archive")
                    image, truth = read_frame(archive, frames[key], Counter())
                    if [(v["role"], tuple(v["box"])) for v in item["truth"]] != truth:
                        raise ValueError("Cached labels differ from native labels")
                    rgb = np.asarray(image)
                    alternatives = {}
                    for mode in modes:
                        start = perf_counter()
                        if mode == "lower_score":
                            boxes = [[*box, confidence] for label, box, confidence in yolox._infer(net, image, MIN_SCORE, 1.)
                                     if label == "player" and confidence < config.PERSON_MIN_SCORE]
                        else:
                            boxes = [box for region in _regions(*image.size, 2 if mode == "halves" else 3)
                                     for box in _view(net, rgb, region) if box[4] >= MIN_SCORE]
                        time[mode] += perf_counter() - start
                        alternatives[mode] = boxes
                        count[mode] += len(boxes)
                    count["frames"] += 1
                    write(dict(game=key[0], frame=key[1], alternatives=alternatives))

        out.mkdir(parents=True, exist_ok=False)
        data = out / "proposals.jsonl"
        write_rows(data, scan)
    dump(out / "manifest.json", dict(split=path.stem, original_manifest_sha256=manifest_hash,
                                     original_features_sha256=digest(path), candidate_rows_sha256=digest(data),
                                     detector_sha256=yolox.SHA256, modes=modes, minimum_score=MIN_SCORE,
                                     baseline_overlap=BASE_OVERLAP, counts=count,
                                     inference_ms_per_frame={mode: 1000 * time[mode] / count["frames"] for mode in modes}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--modes", choices=MODES, nargs="+", default=("lower_score", "halves"))
    args = cli.parse_args()
    collect(args.cache, args.archive, args.modes, args.out)
