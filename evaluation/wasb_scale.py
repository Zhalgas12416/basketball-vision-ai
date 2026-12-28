"""One fixed C.2X scale experiment. Only the nine-tile arm runs inference."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter as clock

import cv2
import numpy as np

from .wasb_compare import ROOT, compare, component, gate, infer, pinned, prepare, require

OFFSETS = tuple((x, y) for y in (0, 270, 540) for x in (0, 480, 960))
SCALE = 1.875
AFFINE = np.array([[1/SCALE, 0, 0], [0, 1/SCALE, 0]])
CONTROL = "dc0dc5a6b6f96885b8cfc895c25a4cbe4cce31df2fc7731b1c29c97c362c7fdb"


def crop_views(frame):
    require(frame.shape == (1080, 1920, 3), "native dimensions")
    return np.stack([
        cv2.warpAffine(frame[y:y+540, x:x+960], AFFINE, (512, 288),
                       flags=cv2.INTER_LINEAR)[:, :, ::-1]
        for x, y in OFFSETS
    ])


def choose(best, hm, index):
    mass, point = component(hm, SCALE)
    if point is None or (best is not None and mass <= best[0]):
        return best
    return mass, [offset + v for offset, v in zip(OFFSETS[index], point)]


def accept(view, hm):
    row = view["row"]
    row["best"] = choose(row.get("best"), hm, view["index"])


def check_time(start, now):
    if now - start >= 120:
        raise TimeoutError("GPU stage reached 120 seconds")


def paired(rows, radius):
    native = compare(rows, radius)
    full = compare([dict(r, native=r["full"]) for r in rows], radius)
    return dict(native=native["native"], full=full["native"], tiled=native["wasb"],
                vs_native=[native["gained"], native["lost"]],
                vs_full=[full["gained"], full["lost"]])


def run(root):
    start = clock()
    control = json.loads(pinned(ROOT/"predictions.json", CONTROL))
    rows = prepare(root, transform=crop_views)
    views = []
    for r, ref in zip(rows, control, strict=True):
        require(all(r[k] == ref[k] for k in ("game", "state", "native")), "control order")
        r["full"] = r["wasb"] = ref["wasb"]
        views.extend(dict(input=r["input"][:, i], index=i, row=r) for i in range(9))
    m = compare(rows, 16)
    require(len(views) == 666 and m["native"] == dict(tp=27, fp=2, fn=33, wrong=1, absent_fp=1, tn=13)
            and m["wasb"] == dict(tp=1, fp=1, fn=59, wrong=1, absent_fp=0, tn=14), "control parity")
    print("Verified controls and 222 timestamps. Starting 333 batches.", flush=True)
    gpu_start = clock()
    times = Counter(prepare=gpu_start-start)
    result = infer(views, times, accept, lambda: check_time(gpu_start, clock()))
    t = clock()
    times["gpu_stage"] = t-gpu_start
    for row in rows:
        row["wasb"] = row["best"][1] if row["best"] else None
    result["pass"] = gate(compare(rows, 16))
    for n in (8, 16, 32):
        result[str(n)] = paired(rows, n)
    for group in ("0", "3", "visible", "partial", "absent"):
        result[group] = paired([r for r in rows if group in (r["game"], r["state"])], 16)
    times["score"] = clock()-t
    (ROOT/"scale-predictions.json").write_text(json.dumps([r["wasb"] for r in rows]))
    times["wall"] = clock()-start
    result["seconds"] = dict(times)
    (ROOT/"scale.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    run(parser.parse_args().runs)
