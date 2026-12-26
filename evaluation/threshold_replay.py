"""Versioned threshold experiments on exhaustive six-tile specialist detections."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from adapters import basketball_yolox
from evaluation import ball_search_pilot as pilot
from evaluation.ball_search_score import score


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(root, rows, cuda):
    versions = [sys.version, cv2.__version__, np.__version__]
    if cuda:
        import onnxruntime

        versions.append(onnxruntime.__version__)
    inputs = []
    previous = {}
    for row in rows:
        clip, frame, pts = row["clip"], int(row["frame"]), float(row["pts"])
        if (
            not np.isfinite(pts)
            or frame < 0
            or str(frame) != row["frame"]
            or not clip.isdecimal()
        ):
            raise ValueError("Expected numeric clip, frame and finite timestamp")
        if inputs and clip != inputs[-1][0] and clip in previous:
            raise ValueError("Keep each clip contiguous")
        last, time = previous.get(clip, (-1, -np.inf))
        if frame <= last or pts <= time:
            raise ValueError("Input order must be strictly causal within each clip")
        previous[clip] = (frame, pts)
        inputs.append([clip, frame, pts, digest(root / clip / f"{frame}.npy")])
    settings = {
        "schema": 1,
        "versions": versions,
        "cuda": cuda,
        "inputs": inputs,
        "tiles": pilot.TILES,
        "floor": 0.05,
        "model": digest(basketball_yolox.MODEL),
        "code": [
            digest(Path(p))
            for p in (__file__, pilot.__file__, basketball_yolox.__file__)
        ],
    }
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def replay(candidates, threshold):
    """Each (frame,tile,3) row stores x, y, confidence. Zero scores mean absent."""
    if not 0.05 <= threshold <= 1:
        raise ValueError("Threshold outside cached detector range")
    scores = candidates[:, :, 2]
    winners = candidates[np.arange(len(scores)), scores.argmax(axis=1)]
    return [p if p[2] >= threshold else None for p in winners.tolist()]


def read_cache(path, key, count):
    with np.load(path, allow_pickle=False) as f:
        data = f["candidates"]
        if f["key"].item() != key or data.shape != (count, len(pilot.TILES), 3):
            raise ValueError("Stale or incompatible cache")
        if (
            f["checksum"].item() != hashlib.sha256(data.tobytes()).hexdigest()
            or not np.isfinite(data).all()
        ):
            raise ValueError("Corrupt detections")
    data.flags.writeable = False
    return data


def save_cache(path, key, data):
    import os
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez(
            f,
            key=key,
            candidates=data,
            checksum=hashlib.sha256(data.tobytes()).hexdigest(),
        )
    try:
        if os.name == "nt":
            os.rename(f.name, path)
        else:
            os.link(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def experiment(rows, labels, data, threshold):
    predictions = [
        {
            "clip": r["clip"],
            "frame": r["frame"],
            "regions": pilot.TILES,
            "best": p,
            "ms": 0,
        }
        for r, p in zip(rows, replay(data, threshold), strict=True)
    ]
    result = score(predictions, labels)
    result.pop("detector_ms")
    result["source_calls"] = result.pop("calls")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument(
        "--thresholds", nargs="+", type=float, default=[0.35, 0.15, 0.5]
    )
    args = parser.parse_args()
    start = perf_counter()
    with (args.root / "labels.csv").open() as f:
        rows = list(csv.DictReader(f))
    labels = {(r["clip"], r["frame"]): r for r in rows}
    if not rows:
        raise ValueError("Empty dataset")
    key = manifest(args.root, rows, args.cuda)
    created = not args.cache.exists()
    if created:
        detector = pilot.Detector(args.cuda)
        data = np.zeros((len(rows), len(pilot.TILES), 3))
        for i, row in enumerate(rows):
            image = np.load(
                args.root / row["clip"] / (row["frame"] + ".npy"), allow_pickle=False
            )
            if image.shape != (1080, 1920, 3) or image.dtype != np.uint8:
                raise ValueError("Expected 1080p uint8 BGR")
            for j, region in enumerate(pilot.TILES):
                data[i, j] = detector(image, region) or [0.0, 0.0, 0.0]
        if key != manifest(args.root, rows, args.cuda):
            raise ValueError("Inputs changed during capture")
        save_cache(args.cache, key, data)
    data = read_cache(args.cache, key, len(rows))
    print(
        json.dumps(
            {
                "build": created,
                "setup_s": perf_counter() - start,
                "key": key,
                "bytes": args.cache.stat().st_size,
            }
        )
    )
    for threshold in args.thresholds:
        start = perf_counter()
        metrics = experiment(rows, labels, data, threshold)
        print(
            json.dumps(
                {
                    "threshold": threshold,
                    "seconds": perf_counter() - start,
                    "metrics": metrics,
                }
            )
        )


if __name__ == "__main__":
    main()
