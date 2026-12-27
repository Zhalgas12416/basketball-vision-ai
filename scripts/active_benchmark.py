"""Evaluate OCR screening on cached tiled proposals and partial role labels."""
import argparse
from collections import Counter
import csv
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from adapters.active_player import cues, decide
from adapters.base_tracker import Observation
from adapters.continuity import associate_players
from adapters.player_cues import MotionSupport
from adapters.player_motion import assignment
from adapters.player_recovery import iou
from adapters.video import VideoFrame
from configs import config


def replay(folder, times):
    for fid, t in sorted(times.items()):
        with Image.open(folder/f"{fid}.png") as src:
            image = src.convert("RGB")
        boxes = json.loads((folder/f"{fid}.proposals.json").read_text())["tiles"]
        yield VideoFrame(fid, t, image), [
            Observation("eval", fid, t, "player", b[:4], "yolox", b[4]) for b in boxes]


def measure(folder, times, labels):
    """Match predictions once before filtering so rejected boxes stay in denominators."""
    motion = MotionSupport()
    tracks = associate_players(replay(folder, times), appearance=True,
                               person_score=config.PERSON_MIN_SCORE,
                               kit_min_score=config.PERSON_MIN_SCORE)
    for frame, people in tracks:
        image = frame.image.copy()
        image.thumbnail((960, 600), Image.Resampling.LANCZOS)
        buf = BytesIO()
        image.save(buf, format="JPEG", quality=83)
        preview = Image.open(buf).convert("RGB")
        signals = cues(preview, frame.image.size, people, frame.timestamp_s, motion)
        matched = {}
        for role in ("player", "other"):
            refs = [r for r in labels if int(r["frame_id"]) == frame.frame_id and r["role"] == role]
            boxes = [[float(r[k]) for k in ("x1","y1","x2","y2")] for r in refs]
            costs = [[1-iou(b,p.bbox_xyxy) if j not in matched else np.inf
                      for j,p in enumerate(people)] for b in boxes]
            for _, j in assignment(costs, .5):
                matched[j] = role
        for j, (p, values) in enumerate(zip(people, signals, strict=True)):
            _, y, _, v = p.bbox_xyxy
            yield dict(frame=frame.frame_id, track=p.temp_track_id, role=matched.get(j),
                       height=(v-y)/frame.image.height, **values)


def fit(rows, keys):
    """L2 logistic regression on labelled matches with an unpenalized intercept."""
    samples = [r for r in rows if r["role"] in ("player", "other")]
    y = np.array([float(r["role"] == "player") for r in samples])
    if len(set(y)) < 2:
        raise ValueError("Need both classes for fitting")
    X = np.array([[1.] + [0. if r[k] is None else 2*r[k]-1 for k in keys] for r in samples])
    w = np.zeros(X.shape[1])
    penalty = np.eye(len(w))
    penalty[0,0] = 0.
    for _ in range(15):
        p = 1/(1+np.exp(-X@w))
        gradient = X.T@(p-y) + penalty@w
        w -= np.linalg.solve((X.T*(p*(1-p)))@X + penalty, gradient)
    return w


def summary(rows):
    counts = Counter()
    for row in rows:
        role = row["role"] or "unlabelled"
        counts[role] += 1
        counts["height_rejected_"+role] += int(not .12 <= row["height"] <= .38)
        counts["screen_rejected_"+role] += int(not decide(row)[1])
        counts["without_motion_rejected_"+role] += int(not decide(dict(row, motion=None))[1])
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--fit", action="store_true", help="Print development coefficients only")
    args = parser.parse_args()
    with args.labels.open(encoding="utf-8-sig", newline="") as stream:
        labels = list(csv.DictReader(stream))
    times = {int(k):v for k,v in json.loads((args.folder/"times.json").read_text()).items()}
    if any(int(r["frame_id"]) not in times or r["role"] not in ("player","other","ignore")
           for r in labels):
        raise ValueError("Check reference frame IDs and roles")
    rows = list(measure(args.folder, times, labels))
    print(json.dumps(summary(rows), indent=2))
    if args.fit:
        print(fit(rows, ["scale", "floor", "perspective"]))


if __name__ == "__main__":
    main()
