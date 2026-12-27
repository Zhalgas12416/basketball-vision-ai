"""Frozen CPU adapters. Only invoked after successful C.2I preflight."""

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from adapters import basketball_yolox, multiscale, yolox
from configs import config
from evaluation import c2_selection, confidence, nms_scale
from evaluation.prospective import (
    B,
    checked_path,
    player_policy,
    read,
    require,
    route,
    video,
)
from evaluation.team_cache import digest

TABLE = "3675710bcfe087d5f882f23da7f40f39b04ef17a22d48c05807bb9a4bf1ede75"


def resources(root, cfg):
    base = read(Path("configs/multigame.json"))
    pins = {
        "player": yolox.SHA256,
        "native": basketball_yolox.SHA256,
        "ebard": B["ebard_sha256"],
        "policy": base["sha256"]["policy"],
        "tables": TABLE,
    }
    files = {k: checked_path(root, cfg["assets"][k]) for k in pins}
    for k, f in files.items():
        require(digest(f) == pins[k], "Wrong asset " + k)
    return files, pins


def players(net, bgr, model, tables, cuts):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    low = [
        {"box": list(b), "confidence": s}
        for label, b, s in yolox._infer(net, image, min(cuts), 1.0)
        if label == "player"
    ]
    flags = confidence.flags([r["box"] for r in low], 640 / 1920)
    cal, full = [], []
    for row, (small, crowded) in zip(low, flags, strict=True):
        row.update(small=small, crowded=crowded)
        b = [*row["box"], row["confidence"]]
        cal.append((b, confidence.calibrated(row, cuts, tables, "both")))
        if b[4] >= config.PERSON_MIN_SCORE:
            full.append(b)
    extra = [
        b
        for region in multiscale._regions(1920, 1080, 2)
        for b in multiscale._view(net, rgb, region)
        if b[4] >= config.PERSON_MIN_SCORE
    ]
    pool = nms_scale.merge(full, extra)

    def features(boxes):
        return c2_selection.features(image, ("prospective", 0), boxes, model)

    return player_policy(
        pool, features(pool)["combined"], cal, lambda union: features(union)["role"]
    )


def top(net, frame, ebard):
    regions = ([[0, 0, 1920], [0, 0, 1080], [840, 0, 1080]] if ebard else []) + B[
        "tiles"
    ]
    best = None
    for x, y, s in regions:
        h = min(1080, s)
        tile = frame[y : y + h, x : x + s]
        if ebard:
            hh = round(h * 704 / s)
            pad = (704 - hh) // 2
            tile = cv2.copyMakeBorder(
                cv2.resize(tile, (704, hh)),
                pad,
                704 - hh - pad,
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=(114,) * 3,
            )
            net.setInput(cv2.dnn.blobFromImage(tile, 1 / 255.0, swapRB=True))
            raw = net.forward()
            require(
                raw.shape == (1, 8, 10164) and np.isfinite(raw).all(),
                "Bad E-BARD output",
            )
            a = raw[0].T
            xy, wh = a[:, :2], a[:, 2:4]
            rs = np.array([704, hh])
            start = np.array([0, pad])
            good = (
                (a[:, 4:].argmax(1) == 0)
                & (a[:, 4] > 0)
                & (xy >= start).all(1)
                & (xy < start + rs).all(1)
                & (wh > 0).all(1)
                & (wh <= 704).all(1)
            )
            if not good.any():
                continue
            # Stable regional top one survives both top-100 and global greedy dedup.
            i = np.argmax(np.where(good, a[:, 4], -1))
            edges = np.stack((xy[i] - wh[i] / 2, xy[i] + wh[i] / 2))
            center = [x, y] + np.clip((edges - start) / rs, 0, 1).mean(0) * [s, h]
            score = float(a[i, 4])
        else:
            net.setInput(cv2.dnn.blobFromImage(tile))
            result = basketball_yolox.decode(
                net.forward(), (x, y, x + s, y + h), (640, 640), B["native_tile_cut"]
            )
            if result is None:
                continue
            box, score = result
            center = box.reshape(2, 2).mean(0)
        if best is None or score > best[2]:
            best = [*center.tolist(), score]
    return best


def collect(files, paths, games):
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)
    model = read(files["policy"])["role_model"]
    tables = {k: {tuple(x): y for x, y in v} for k, v in read(files["tables"]).items()}
    cuts = read(Path("configs/confidence.json"))["thresholds"]
    output = [
        {
            "sha256": g["sha256"],
            "frames": [
                {"frame": r["frame"], "source_pts": r["source_pts"]}
                for r in g["frames"]
            ],
        }
        for g in games
    ]
    times = {}
    for arm in ("player", "native", "ebard"):
        start = perf_counter()
        net = None
        calls = 0
        for file, g, record in zip(paths, games, output, strict=True):
            requested = {
                r["frame"]: r
                for r, s in zip(record["frames"], g["frames"], strict=True)
                if (
                    s["players"]
                    if arm == "player"
                    else arm == "native" or r["native"] is None
                )
            }
            if not requested:
                continue
            if net is None:
                net = cv2.dnn.readNetFromONNX(str(files[arm]))
                net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            require(digest(file) == g["sha256"], "Changed source")
            for i, pts, tb, f in video(file):
                if i not in requested:
                    continue
                row = requested.pop(i)
                require(
                    row["source_pts"] == pts and g["time_base"] == tb, "Changed PTS"
                )
                bgr = f.to_ndarray(format="bgr24")
                if arm == "player":
                    row["base"], row["rescue"] = players(net, bgr, model, tables, cuts)
                elif arm == "native":
                    row["native"] = top(net, bgr, False)
                else:
                    row["extra"] = route(
                        row["native"], lambda net=net, bgr=bgr: top(net, bgr, True)
                    )[1]
                calls += 1
                if not requested:
                    break
            require(
                not requested and digest(file) == g["sha256"],
                "Incomplete or changed source",
            )
        del net
        times[arm] = {"wall_s": perf_counter() - start, "frames": calls}
    return output, times
