"""Offline ball search experiment. Run from repository root, labels stay local."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from adapters import basketball_yolox as specialist
from adapters import yolox

TILES = [(x, y, 640) for y in (0, 440) for x in (0, 640, 1280)]
OVERLAP = [(x, y, 640) for y in (0, 440) for x in (0, 430, 850, 1280)]


def crop(center, side):
    x, y = np.clip(
        np.rint(center).astype(int) - side // 2, 0, [1920 - side, 1080 - side]
    )
    return int(x), int(y), side


class Detector:
    def __init__(self, cuda):
        specialist.verify_model()
        self.general = yolox._network()
        self.cuda = cuda
        if cuda:
            import onnxruntime as ort

            provider = (
                "CUDAExecutionProvider",
                {"cudnn_conv_algo_search": "HEURISTIC", "gpu_mem_limit": 3221225472},
            )
            self.net = ort.InferenceSession(
                str(specialist.MODEL), providers=[provider, "CPUExecutionProvider"]
            )
            if self.net.get_providers()[0] != provider[0]:
                raise RuntimeError("CUDA unavailable")
            self.key = self.net.get_inputs()[0].name
        else:
            self.net = cv2.dnn.readNetFromONNX(str(specialist.MODEL))

    def __call__(self, image, roi):
        x, y, side = roi
        if side == -1:
            for label, box, score in yolox._infer(
                self.general, Image.fromarray(image[:, :, ::-1]), 1.0, 0.05
            ):
                if label == "basketball":
                    return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, score]
            return None
        h = min(1080, side)
        height = round(h * 640 / side)
        tile = cv2.resize(image[y : y + h, x : x + side], (640, height))
        tile = cv2.copyMakeBorder(
            tile, 0, 640 - height, 0, 0, cv2.BORDER_CONSTANT, value=(114,) * 3
        )
        blob = cv2.dnn.blobFromImage(tile)
        if self.cuda:
            raw = self.net.run(None, {self.key: blob})[0]
        else:
            self.net.setInput(blob)
            raw = self.net.forward()
        hit = specialist.decode(raw, (x, y, x + side, y + h), (640, height), 0.05)
        if hit:
            (l, t, r, b), score = hit
            return [float((l + r) / 2), float((t + b) / 2), score]


def shift(prev, gray, point=None):
    if prev is None:
        return np.zeros(2)
    if point is None:
        return np.array(cv2.phaseCorrelate(prev.astype("f"), gray.astype("f"))[0]) * 4
    xy = np.float32(point).reshape(1, 1, 2) / 4
    dest, valid, _ = cv2.calcOpticalFlowPyrLK(prev, gray, xy, None)
    return (dest - xy).reshape(2) * 4 if valid.item() else np.zeros(2)


class Search:
    def __init__(self, mode):
        self.mode = mode
        self.last = self.time = self.prev = None
        self.cov = np.diag([36.0, 36.0, 250000.0, 250000.0])
        self.state = np.zeros(4)
        self.turn = 0

    def step(self, image, t, detect, threshold=0.35):
        mode = self.mode
        gray = cv2.cvtColor(cv2.resize(image, (480, 270)), cv2.COLOR_BGR2GRAY)
        dt = 0 if self.time is None else t - self.time
        self.time = t
        F = np.eye(4)
        age = None if self.last is None else t - self.last[0]
        F[:2, 2:] = np.eye(2) * dt
        G = np.vstack([np.eye(2) * dt**2 / 2, np.eye(2) * dt])
        self.cov = F @ self.cov @ F.T + 3000**2 * G @ G.T
        self.state = F @ self.state
        lost = self.last is None or t - self.last[0] > 0.15
        if mode in ("general", "full", "tiles", "overlap", "wide", "uniform"):
            regions = {
                "general": [(0, 0, -1)],
                "full": [(0, 0, 1920)],
                "tiles": TILES,
                "overlap": OVERLAP,
                "wide": [(0, 0, 1080), (840, 0, 1080)],
                "uniform": [TILES[self.turn % 6]],
            }[mode]
        elif lost:
            regions = [TILES[self.turn % 6]] if mode == "budget" else TILES
        else:
            t0, point, velocity = self.last
            center = self.state[:2].copy()
            if mode == "last":
                center = point
            if mode == "velocity":
                center = point + velocity * (t - t0)
            if mode in ("flow", "camera"):
                center = point + shift(
                    self.prev, gray, point if mode == "flow" else None
                )
            side = (
                int(np.clip(320 + 6 * np.sqrt(self.cov[0, 0]), 384, 960))
                if mode == "adaptive"
                else 640
            )
            regions = [crop(center, side)]
        self.turn += 1
        hits = []
        reasons = []
        for roi in regions:
            hit = detect(roi)
            if not hit or hit[2] < threshold:
                continue
            x, y, _score = hit
            z = np.array([x, y])
            if mode == "change" and self.prev is not None:
                u, v = np.clip(np.int32(z / 4), 4, [476, 266])
                diff = cv2.absdiff(
                    gray[v - 4 : v + 4, u - 4 : u + 4],
                    self.prev[v - 4 : v + 4, u - 4 : u + 4],
                )
                if diff.mean() < 8:
                    reasons.append("static")
                    continue
            delta = z - self.state[:2]
            if (
                mode == "gate"
                and not lost
                and delta @ np.linalg.solve(self.cov[:2, :2] + 36 * np.eye(2), delta)
                > 16
            ):
                reasons.append("innovation")
                continue
            hits.append(hit)
        self.prev = gray
        best = max(hits, key=lambda h: h[2], default=None)
        if best:
            z = np.asarray(best[:2])
            if lost:
                self.state = np.r_[z, 0.0, 0.0]
                self.cov = np.diag([36.0, 36.0, 250000.0, 250000.0])
                velocity = np.zeros(2)
            else:
                velocity = (z - self.last[1]) / (t - self.last[0])
                K = self.cov[:, :2] @ np.linalg.inv(self.cov[:2, :2] + 36 * np.eye(2))
                self.state += K @ (z - self.state[:2])
                self.cov -= K @ self.cov[:2, :]
            self.last = t, z, velocity
        return (
            best,
            regions,
            reasons,
            "lost" if lost else "tracked" if abs(age - dt) < 1e-7 else "uncertain",
        )


MODES = [
    "general",
    "full",
    "wide",
    "tiles",
    "overlap",
    "uniform",
    "budget",
    "last",
    "velocity",
    "kalman",
    "adaptive",
    "camera",
    "flow",
    "change",
    "gate",
]


def run(root, out, cuda):
    out.mkdir(exist_ok=False)
    detector = Detector(cuda)
    log = []
    with (root / "labels.csv").open() as file:
        rows = list(csv.DictReader(file))
    searches = {}
    for row in rows:
        clip, frame = row["clip"], row["frame"]
        image = np.load(root / clip / (frame + ".npy"))
        if image.shape != (1080, 1920, 3):
            raise ValueError("Pilot requires 1920x1080 BGR")
        cache = {}

        def detect(roi, cache=cache, image=image):
            if roi not in cache:
                start = perf_counter()
                hit = detector(image, roi)
                cache[roi] = hit, (perf_counter() - start) * 1000
            return cache[roi][0]

        for mode in MODES + ["tiles15", "kalman15", "oracle"]:
            start = perf_counter()
            if mode == "oracle":
                if not row["u"]:
                    continue
                regions = [crop(np.array([float(row["u"]), float(row["v"])]), 640)]
                best, reasons, state = detect(regions[0]), [], "oracle"
                if best and best[2] < 0.35:
                    best = None
            else:
                key = clip, mode
                if key not in searches:
                    searches[key] = Search(mode.removesuffix("15"))
                best, regions, reasons, state = searches[key].step(
                    image,
                    float(row["pts"]),
                    detect,
                    0.15 if mode.endswith("15") else 0.35,
                )
            log.append(
                {
                    "clip": clip,
                    "frame": frame,
                    "mode": mode,
                    "best": best,
                    "regions": regions,
                    "reasons": reasons,
                    "state": state,
                    "ms": sum(cache[r][1] for r in regions),
                    "elapsed_ms": (perf_counter() - start) * 1000,
                }
            )
        with (out / "crops.jsonl").open("a") as f:
            print(json.dumps([clip, frame, list(cache.items())]), file=f)
    (out / "search.json").write_text(json.dumps(log))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    run(args.root, args.out, args.cuda)
