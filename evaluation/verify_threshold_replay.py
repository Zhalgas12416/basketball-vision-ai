"""Check fixed-tile replays against independent detector calls, one threshold at a time."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from evaluation import threshold_replay as tr


def fresh(detector, root, rows, labels, threshold):
    predictions = []
    for row in rows:
        image = np.load(
            root / row["clip"] / (row["frame"] + ".npy"), allow_pickle=False
        )
        hits = (detector(image, roi) for roi in tr.pilot.TILES)
        best = max(
            (p for p in hits if p and p[2] >= threshold),
            key=lambda p: p[2],
            default=None,
        )
        predictions.append(
            {
                "clip": row["clip"],
                "frame": row["frame"],
                "regions": tr.pilot.TILES,
                "best": best,
                "ms": 0,
            }
        )
    metrics = tr.score(predictions, labels)
    metrics.pop("detector_ms")
    metrics["source_calls"] = metrics.pop("calls")
    return [r["best"] for r in predictions], metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument(
        "--thresholds", type=float, nargs="+", default=[0.35, 0.15, 0.5]
    )
    args = parser.parse_args()
    start = perf_counter()
    with (args.root / "labels.csv").open() as f:
        rows = list(csv.DictReader(f))
    labels = {(r["clip"], r["frame"]): r for r in rows}
    key = tr.manifest(args.root, rows, args.cuda)
    data = tr.read_cache(args.cache, key, len(rows))
    setup = perf_counter() - start
    detector = tr.pilot.Detector(args.cuda)
    first = rows[0]
    detector(
        np.load(args.root / first["clip"] / (first["frame"] + ".npy")),
        tr.pilot.TILES[0],
    )
    warmup = perf_counter() - start - setup
    print(
        json.dumps(
            {"key": key, "validate_s": setup, "model_load_and_warmup_s": warmup}
        ),
        flush=True,
    )
    for q in args.thresholds:
        start = perf_counter()
        metrics = tr.experiment(rows, labels, data, q)
        cached = perf_counter() - start
        start = perf_counter()
        points, actual = fresh(detector, args.root, rows, labels, q)
        elapsed = perf_counter() - start
        if points != tr.replay(data, q) or actual != metrics:
            raise ValueError(f"Detector replay disagreement at {q}")
        print(
            json.dumps(
                {
                    "threshold": q,
                    "frames": len(rows),
                    "fresh_s": elapsed,
                    "replay_s": cached,
                    "exact": True,
                }
            ),
            flush=True,
        )
    if key != tr.manifest(args.root, rows, args.cuda):
        raise ValueError("Input changed during benchmark")


if __name__ == "__main__":
    main()
