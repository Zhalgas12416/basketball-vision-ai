"""Proposal sidecar for frozen development images. No edits to human labels."""

import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from adapters import basketball_yolox as model

ROOT = Path(__file__).resolve().parents[1] / "runs"
BASE = ROOT / "studio_eval" / "arrays"
WORK = ROOT / "b3"


def rows():
    with (BASE / "labels.csv").open(encoding="utf8") as f:
        return [r for r in csv.DictReader(f) if r["split"] == "dev" and r["u"]]


def image(row):
    if row["split"] != "dev":
        raise ValueError("Development images only")
    a = np.load(
        BASE / str(int(row["clip"])) / (str(int(row["frame"])) + ".npy"),
        allow_pickle=False,
    )
    if hashlib.sha256(a).hexdigest() != row["array_sha256"]:
        raise ValueError("Image changed")
    return a


def bounded(box):
    a, b, c, d = map(round, box)
    if min(c, 1920) > max(0, a) and min(d, 1080) > max(0, b):
        return [max(0, a), max(0, b), min(1920, c), min(1080, d)]


def propose(im, r, net):
    u, v = int(r["u"]), int(r["v"])
    boxes = {}

    def square(side):
        h = side / 2
        return bounded([u - h, v - h, u + h, v + h])

    if r["diameter"]:
        boxes["drag"] = square(float(r["diameter"]))
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    patch = cv2.getRectSubPix(gray, (129, 129), (u, v))
    blur = cv2.GaussianBlur(patch, (5, 5), 1)
    edge = cv2.Canny(blur, 28, 78)
    contours, _ = cv2.findContours(
        cv2.morphologyEx(edge, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)),
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_NONE,
    )
    valid = [
        c
        for c in contours
        if len(c) >= 12
        and 60 < cv2.contourArea(c) < 5500
        and cv2.pointPolygonTest(c, (64, 64), True) >= -2
    ]
    if valid:
        c = max(valid, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        boxes["edge"] = bounded(
            [u + x - 64, v + y - 64, u + x + w - 64, v + y + h - 64]
        )
        ellipse = cv2.fitEllipse(c)
        if max(ellipse[1]) < 128:
            pts = cv2.boxPoints(ellipse)
            boxes["ellipse"] = bounded(
                [*(pts.min(0) + [u - 64, v - 64]), *(pts.max(0) + [u - 64, v - 64])]
            )
    circles = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT, 1, 6, param1=80, param2=12, minRadius=6, maxRadius=52
    )
    if circles is not None:
        x, y, h = min(circles[0], key=lambda p: np.linalg.norm(p[:2] - 64))
        if np.hypot(x - 64, y - 64) < 12:
            boxes["circle"] = bounded(
                [u + x - 64 - h, v + y - 64 - h, u + x - 64 + h, v + y - 64 + h]
            )
    y, x = np.indices(edge.shape)
    radius = np.hypot(x - 64, y - 64)
    counts = np.bincount(np.rint(radius[edge > 0]).astype(int), minlength=65)
    score = np.convolve(counts, [1, 2, 1], mode="same")[7:50] / np.sqrt(
        np.arange(7, 50)
    )
    if score.max() > 0:
        boxes["radial"] = square(2 * (7 + score.argmax()))
    l, t = max(0, min(u - 320, 1280)), max(0, min(v - 320, 440))
    net.setInput(cv2.dnn.blobFromImage(im[t : t + 640, l : l + 640]))
    hit = model.decode(net.forward(), (l, t, l + 640, t + 640), (640, 640), 0.05)
    if hit:
        b = hit[0]
        if np.linalg.norm(b.reshape(2, 2).mean(0) - [u, v]) <= 20:
            boxes["detector"] = bounded(b)
    return {k: b for k, b in boxes.items() if b}


def main():
    model.verify_model()
    cv2.setNumThreads(6)
    net = cv2.dnn.readNetFromONNX(str(model.MODEL))
    WORK.mkdir(exist_ok=True)
    with (WORK / "methods.jsonl").open("x") as f:
        for i, r in enumerate(rows()):
            record = {"row": r, "boxes": propose(image(r), r, net)}
            print(json.dumps(record), file=f, flush=True)
            if i % 50 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    main()
