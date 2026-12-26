"""Collect fixed-crop basketball candidates. Labels never enter detection."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from evaluation import ball_search_pilot as pilot
from evaluation.threshold_replay import digest, manifest

REGIONS = [(0, 0, 1920), (0, 0, 1080), (840, 0, 1080), *pilot.TILES]


def key_for(root, rows, cuda):
    signature = [manifest(root, rows, cuda), REGIONS, digest(Path(__file__))]
    return hashlib.sha256(json.dumps(signature).encode()).hexdigest()


def collect(root, out, cuda):
    with (root / "labels.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    out.mkdir(exist_ok=False, parents=True)
    key = key_for(root, rows, cuda)
    t = time.perf_counter()
    detector = pilot.Detector(cuda)
    detector(np.zeros((1080, 1920, 3), dtype=np.uint8), REGIONS[0])
    warm = time.perf_counter() - t
    print("Setup + warmup", warm, flush=True)
    t = time.perf_counter()
    with (out / "raw.jsonl").open("x") as f:
        for n, r in enumerate(rows):
            image = np.load(
                root / r["clip"] / (r["frame"] + ".npy"), allow_pickle=False
            )
            if (
                image.shape != (1080, 1920, 3)
                or image.dtype != np.uint8
                or hashlib.sha256(image).hexdigest() != r["array_sha256"]
            ):
                raise ValueError("Invalid frame")
            hits = []
            times = []
            for region in REGIONS:
                start = time.perf_counter()
                hits.append(detector(image, region))
                times.append((time.perf_counter() - start) * 1000)
            print(
                json.dumps([r["clip"], r["frame"], hits, times], allow_nan=False),
                file=f,
                flush=True,
            )
            if (n + 1) % 100 == 0:
                print(n + 1, round(time.perf_counter() - t, 2), flush=True)
    elapsed = time.perf_counter() - t
    if key != key_for(root, rows, cuda):
        raise ValueError("Inputs changed")
    meta = {
        "key": key,
        "backend_cuda": cuda,
        "regions": REGIONS,
        "count": len(rows),
        "raw_sha256": digest(out / "raw.jsonl"),
        "setup_s": warm,
        "collect_s": elapsed,
    }
    (out / "complete.json").write_text(json.dumps(meta, indent=2))
    print(meta, flush=True)


def verified(root, out, cuda):
    meta = json.loads((out / "complete.json").read_text())
    with (root / "labels.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if (
        meta["key"] != key_for(root, rows, cuda)
        or digest(out / "raw.jsonl") != meta["raw_sha256"]
    ):
        raise ValueError("Stale or damaged predictions")
    raw = [json.loads(line) for line in (out / "raw.jsonl").read_text().splitlines()]
    for row, (clip, frame, hits, times) in zip(rows, raw, strict=True):
        if (
            (clip, frame) != (row["clip"], row["frame"])
            or len(hits) != len(REGIONS)
            or len(times) != len(REGIONS)
        ):
            raise ValueError("Unexpected detection sequence")
    return rows, raw


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cuda", action="store_true")
    args = p.parse_args()
    collect(args.root, args.out, args.cuda)
