"""Single C2AS S1 cache-only court gate. No video, model or tuning."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from evaluation import c2as as prev
from evaluation.c2ar import check
from evaluation.team_statistics import match

SEL = "97d0445cb6b0ec293c99a568c93cd924ad83d7ce27d315b15d93934505952788"
PRED = "f4081efadad75041bb222a61f4b1a1729926b3d2642b70a0aa45ba26c67a0a1e"
CAL = "6569076e078f5459814de51bea3d33fa2d94fc55"
CORNERS = {1: (0, 0), 6: (0, 1505), 12: (950, 1505), 9: (950, 0)}


def calibration():
    raw = Path("runs/c2at/Indoor.ndjson").read_bytes()
    check(len(raw) == 16176 and hashlib.sha1(b"blob 16176\0"+raw).hexdigest() == CAL, "Calibration pin")
    data = json.loads(raw)
    meta = data["media_attributes"]
    check((meta["width"], meta["height"]) == (1280, 720), "Calibration resolution")
    project, = data["projects"].values()
    label, = project["labels"]
    points = {o["value"]: [o["point"]["x"], o["point"]["y"]]
              for o in label["annotations"]["objects"]}
    src = np.float32([points[f"key_{k}_tokoha"] for k in CORNERS])
    dst = np.float32(list(CORNERS.values()))
    check(cv2.isContourConvex(src), "Nonconvex court")
    h, mask = cv2.findHomography(src, dst)
    check(h is not None and mask.all() and np.linalg.matrix_rank(h) == 3, "Invalid homography")
    h[:2] /= 100
    proj = np.c_[src, np.ones(4)] @ h.T
    h /= np.sign(proj[0, 2])
    check(np.all(proj[:, 2]*proj[0, 2] > 0), "Court crosses horizon")
    err = np.linalg.norm(proj[:, :2]/proj[:, 2:] - dst.astype(float)/100, axis=1)
    check(err.max() < 1e-5, "Corner reprojection")
    return h, float(err.max())


def inside(x, y):
    # Exact Euclidean distance to the closed rectangle, including rounded corners.
    return math.hypot(max(0, -x, x-9.50), max(0, -y, y-15.05)) <= 0.5 + 1e-12


def decision(h, box):
    l, _, r, b = box
    u, v, w = h @ [(l+r)/2, b, 1.]
    if not np.isfinite([u, v, w]).all() or w <= 1e-12:
        return None
    return inside(u/w, v/w)


def links(truth, preds, indices):
    refs = [dict(id=k, box=truth[k][1]) for k in sorted(truth)]
    boxes = [dict(id=i, box=preds[i][0]) for i in indices]
    return {r["id"]: p["id"] for r, p, _ in match(refs, boxes, .5)
            if r is not None and p is not None}


def paired(before, after, kept):
    common = before.keys() & after.keys()
    return Counter(retained_refs=len(common), lost_refs=len(before.keys()-after.keys()),
                   gained_refs=len(after.keys()-before.keys()),
                   reassigned=sum(before[i] != after[i] for i in common),
                   removed_matched=sum(i not in kept for i in before.values()),
                   lost_detection_matches=len(set(before.values()) - set(after.values())))


def main():
    start = perf_counter()
    h, err = calibration()
    root = Path("../c2as/runs/c2as")
    def read(name, pin):
        raw = (root/name).read_bytes()
        check(prev.digest(raw) == pin, "Cache pin")
        return json.loads(raw)
    selection = read("selection.json", SEL)
    cache = read("predictions.json", PRED)
    check(cache["selection"] == SEL and selection["video"] == prev.VIDEO
          and selection["clip"] == prev.S1, "S1 binding")
    raw = (root/Path(prev.S1).name).read_bytes()
    prev.ar.verify_blob(prev.S1, raw)
    truth = prev.ar.parse(raw.decode(), prev.ar.Schema(1, 0, "xywh", ",", {("-1",)*4:"player"}))
    orig = cache["rows"]
    check(tuple(x[0] for x in selection["frames"]) == prev.ar.sample(truth)
          == tuple(row[1] for row in orig), "Selection order")
    base = prev.partial_score(truth, orig)
    check((base["frames"], base["tp"], base["fp"], base["fn"]) == (100,529,250,71), "Baseline")
    t = perf_counter()
    filtered, indices = [], []
    counts = Counter()
    for key, i, preds in orig:
        flags = [decision(h, box) for box, _ in preds]
        counts["invalid_kept"] += flags.count(None)
        kept = [j for j, flag in enumerate(flags) if flag is not False]
        indices.append(kept)
        filtered.append([key, i, [preds[j] for j in kept]])
    gate_s = perf_counter()-t
    result = prev.partial_score(truth, filtered)
    for (_, i, preds), kept in zip(orig, indices, strict=True):
        counts.update(paired(links(truth[i], preds, range(len(preds))), links(truth[i], preds, kept), kept))
    check(counts["retained_refs"]+counts["lost_refs"] == base["tp"]
          and counts["retained_refs"]+counts["gained_refs"] == result["tp"], "Pairing")
    passed = result["precision"] >= .8 and max(counts["lost_refs"], counts["lost_detection_matches"]) <= 2
    print(json.dumps(dict(base=base, gated=result, paired=counts, passed=passed,
                          max_corner_error_m=err, gate_s=gate_s, total_s=perf_counter()-start)))


if __name__ == "__main__":
    main()
