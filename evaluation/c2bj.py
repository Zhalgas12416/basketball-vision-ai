"""One CPU pass over pinned C2AY tiles, then offline raw proposal ceilings."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import av
import cv2
import numpy as np

from evaluation import c2ax as ax, c2ay as ay, c2ba as ba
from evaluation.c2ar import check
from evaluation.c2av import digest, write


SOURCE = Path("../c2ay/runs/c2ay")
ROOT = Path("runs/c2bj")
PINS = {**ay.PINS,
        "prereg.json": "30f8d7beb1ca0ef0612451de6995604840f664521fd068643f66c0a25caafc0f",
        "specialist.json": "459c372d8d100b8d9f4dbf8c8e078c7d5f6fcc05e753d0f8db9b5d83e1509e6f"}
BUDGETS = (20, 100, 300, None)
MODES = ("winner", "specific")
SHAPE = (len(ay.IDS), len(ay.REGIONS), 8400, 15)
CALLS = SHAPE[0] * SHAPE[1]
LIMIT_S = 180
RAW_MIN, TOP100_MIN = 235, 225


def native(raw, region):
    check(raw.shape == (8400, 15) and np.isfinite(raw).all(), "Invalid detector output")
    check(np.all((raw[:, 4:] >= 0) & (raw[:, 4:] <= 1)), "Invalid probability")
    x, y, right, bottom = region
    check((right-x, bottom-y) == (1280, 1080), "Unexpected view")
    cx, cy, w, h = raw[:, :4].astype(np.float64).T
    valid = ((0 <= cx) & (cx < 640) & (0 <= cy) & (cy < 540) &
             (0 < w) & (w <= 640) & (0 < h) & (h <= 540))
    corners = np.column_stack((2*cx-w, 2*cy-h, 2*cx+w, 2*cy+h))
    boxes = np.clip(corners, 0, 1280)
    valid &= (boxes[:, 2]-boxes[:, 0] >= 1) & (boxes[:, 3]-boxes[:, 1] >= 1)
    boxes[:, 3] = np.minimum(boxes[:, 3], 1080)
    return boxes[valid] + [x, y, x, y], raw[valid, 4:]


def rank(scores, target, mode):
    classes = {"player": ax.PLAYER_CLASSES, "ball": (0,)}[target]
    probabilities = scores[:, 1:]
    if mode == "winner":
        ids = np.flatnonzero(np.isin(probabilities.argmax(axis=1), classes))
    else:
        check(mode == "specific", "Unknown ranking")
        ids = np.arange(len(scores))
    confidence = scores[ids, 0] * probabilities[ids][:, classes].max(axis=1)
    return ids[np.argsort(-confidence, kind="stable")]


def players(refs, boxes):
    if len(boxes) == 0:
        return 0
    lo = np.maximum(refs[:, None, :2], boxes[:, :2])
    hi = np.minimum(refs[:, None, 2:], boxes[:, 2:])
    overlap = np.maximum(hi-lo, 0).prod(axis=2)
    area = np.prod(refs[:, 2:]-refs[:, :2], axis=1)
    other = np.prod(boxes[:, 2:]-boxes[:, :2], axis=1)
    possible = (overlap >= .5 * (area[:, None] + other - overlap)).any(axis=0)
    return ba.ceiling(refs.tolist(), boxes[possible].tolist())


def ball(reference, boxes):
    centers = (boxes[:, :2]+boxes[:, 2:])/2
    return bool(np.any(((centers-ba.center(reference))**2).sum(axis=1) <= 16**2))


def passes(raw, top100):
    return raw >= RAW_MIN and top100 >= TOP100_MIN


def frame_pins(rows):
    check(tuple(r[0] for r in rows) == ay.IDS, "Missing or reordered frames")
    check(all(pts == (n-1)*512 and len(h) == 64 and len(tiles) == 6
              for n, pts, h, tiles in rows), "Invalid frame metadata")
    return {n: (pts, h) for n, pts, h, _ in rows}


def inputs():
    for name, pin in PINS.items():
        check(digest(SOURCE/name) == pin, name)
    cached = json.loads((SOURCE/"specialist.json").read_text())
    check(cached["calls"] == CALLS == 150, "Forward count")
    rows = cached["rows"]
    pins = frame_pins(rows)
    plan = dict(base="843923ba3a0f19996b435340bf75a286a6ec7276", pins=PINS, weights=ax.SHA,
                frames=[[n, pts, h] for n, (pts,h) in pins.items()], regions=ay.REGIONS,
                code=digest(Path(__file__)), classes=ax.PLAYER_CLASSES, ball=0, ranks=MODES,
                budgets=BUDGETS, stable_tie="original row index", iou=.5, distance_px=16,
                gate=dict(mode="winner", all_min=RAW_MIN, top100_min=TOP100_MIN),
                max_forwards=CALLS, deadline_s=LIMIT_S, device="CPU",
                versions=[sys.version, cv2.__version__, np.__version__, av.__version__])
    return rows, plan


class Recorder:
    def __init__(self, net):
        self.net = net
        self.outputs = np.empty(SHAPE, np.float32)
        self.count = 0

    def setInput(self, blob):
        self.net.setInput(blob)

    def forward(self):
        check(self.count < CALLS, "Forward limit")
        raw = self.net.forward()
        check(raw.shape == (1,8400,15) and raw.dtype == np.float32, "Output shape or dtype")
        self.outputs[divmod(self.count, len(ay.REGIONS))] = raw[0]
        self.count += 1
        return raw


def capture():
    start = perf_counter()
    rows, plan = inputs()
    check(digest(ax.MODEL) == ax.SHA, "Detector hash")
    ROOT.mkdir(parents=True, exist_ok=False)
    write(ROOT/"prereg.json", plan)
    plan_hash = digest(ROOT/"prereg.json")
    net = cv2.dnn.readNetFromONNX(str(ax.MODEL))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    recorder = Recorder(net)
    with patch.object(ay, "ROOT", SOURCE):
        _, tile_s, calls = ay.collect("specialist", recorder, frame_pins(rows))
    check(calls == recorder.count == CALLS, "Incomplete capture")
    raw = ROOT/"raw.npz"
    with raw.open("xb") as f:
        np.savez_compressed(f, rows=recorder.outputs)
    seal = dict(plan_sha256=plan_hash, raw_sha256=digest(raw), forwards=calls,
                tile_s=tile_s, capture_s=perf_counter()-start)
    write(ROOT/"seal.json", seal)


def verify_seal(path, seal, plan_hash):
    check(seal["forwards"] == CALLS and seal["plan_sha256"] == plan_hash, "Plan mismatch")
    check(digest(path) == seal["raw_sha256"], "Cache mismatch")


def measure_frame(raw, labels):
    refs = np.array([labels[i][1] for i in range(10)], dtype=np.float64)
    tiles = [native(tile, region) for tile, region in zip(raw, ay.REGIONS, strict=True)]
    result = {}
    for mode in MODES:
        ordered = {target: [boxes[rank(scores, target, mode)] for boxes, scores in tiles]
                   for target in ("player", "ball")}
        for k in BUDGETS:
            p, b = (np.concatenate([tile[:k] for tile in ordered[target]])
                    for target in ("player", "ball"))
            result[f"{mode}_{k or 'all'}"] = dict(
                players=players(refs, p), ball_hits=int(ball(labels[10][1], b)),
                player_proposals=len(p), ball_proposals=len(b))
    return result


def score():
    old, plan = inputs()
    frozen = ROOT/"prereg.json"
    check(json.loads(frozen.read_text()) == json.loads(json.dumps(plan)), "Frozen inputs changed")
    seal = json.loads((ROOT/"seal.json").read_text())
    path = ROOT/"raw.npz"
    verify_seal(path, seal, digest(frozen))
    with np.load(path, allow_pickle=False) as archive:
        raw = archive["rows"]
    check(raw.shape == SHAPE and raw.dtype == np.float32, "Incomplete tensors")
    for (_, _, _, prior), tiles in zip(old, raw, strict=True):
        for cached, tile in zip(prior, tiles, strict=True):
            check(ay.specialist(tile[None]) == cached, "C2AY replay mismatch")
    labels = ay.parse_roles((SOURCE/"roles.csv").read_text())
    baseline = ba.audit([(n, r) for n, _, _, r in old], labels, ay.REGIONS, ba.indoors, ay.merge)
    check(baseline["refs"] == 250 and baseline["player_pre_seam_max"] == 225 and
          baseline["player_post_seam_max"] == 224 and baseline["player_post_nms_max"] == 222
          and baseline["ball_winner"] == 4, "Reference mismatch")
    frames = {str(n): measure_frame(frame, labels[n]) for n, frame in zip(ay.IDS, raw, strict=True)}
    totals = {key: {field: sum(f[key][field] for f in frames.values()) for field in metrics}
              for key, metrics in frames[str(ay.IDS[0])].items()}
    passed = passes(totals["winner_all"]["players"], totals["winner_100"]["players"])
    return dict(seal=seal, baseline=baseline, ceilings=totals, passed=passed, frames=frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Read the sealed cache without inference")
    args = parser.parse_args()
    start = perf_counter()
    if not args.replay:
        subprocess.run([sys.executable, "-c", "from evaluation.c2bj import capture; capture()"],
                       timeout=LIMIT_S, check=True)
    report = score()
    if args.replay:
        saved = json.loads((ROOT/"report.json").read_text())
        check(report == {k: saved[k] for k in report}, "Offline replay differs")
    else:
        write(ROOT/"report.json", dict(**report, elapsed_s=perf_counter()-start))
    print(json.dumps({k: v for k, v in report.items() if k != "frames"}, sort_keys=True))


if __name__ == "__main__":
    main()
