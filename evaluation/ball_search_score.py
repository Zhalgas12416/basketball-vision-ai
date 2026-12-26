"""Score ball_search_pilot records, separating annotated negatives and misses."""

import csv
import json
import math
import sys
from itertools import groupby
from pathlib import Path

import numpy as np


def score(rows, labels, tolerance=16):
    tp = fp = fn = negative = neg_fp = inside = 0
    distances = []
    relative = []
    gaps = []
    wrong_runs = []
    for _, seq in groupby(rows, key=lambda p: p["clip"]):
        gap = wrong = 0
        for p in seq:
            r = labels[p["clip"], p["frame"]]
            hit = p["best"]
            visible = r["state"] in ("visible", "partial")
            if r["state"] == "unresolved":
                gap = wrong = 0
                continue
            ok = False
            if visible:
                x, y = float(r["u"]), float(r["v"])
                inside += any(
                    s == -1 or (l <= x < l + s and t <= y < t + s)
                    for l, t, s in p["regions"]
                )
                if hit:
                    d = math.hypot(hit[0] - x, hit[1] - y)
                    distances.append(d)
                    if r["diameter"] not in (None, ""):
                        relative.append(d / float(r["diameter"]))
                    ok = d <= tolerance
                tp += ok
                fn += not ok
            else:
                negative += 1
                neg_fp += bool(hit)
            bad = bool(hit) and not ok
            fp += bad
            gap = gap + 1 if visible and not ok else 0
            wrong = wrong + 1 if bad else 0
            gaps.append(gap)
            wrong_runs.append(wrong)
    q = lambda x, k: float(np.percentile(x, k)) if x else None
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "negative": negative,
        "negative_fp": neg_fp,
        "inside": inside,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        "max_gap": max(gaps, default=0),
        "max_false_run": max(wrong_runs, default=0),
        "median_px": q(distances, 50),
        "p95_px": q(distances, 95),
        "mean_px": float(np.mean(distances)) if distances else None,
        "median_diameters": q(relative, 50),
        "calls": sum(len(p["regions"]) for p in rows),
        "pixels": sum(
            sum(1920 * 1080 if s in (-1, 1920) else s * s for _, _, s in p["regions"])
            for p in rows
        ),
        "detector_ms": sum(p["ms"] for p in rows) / len(rows),
    }


def report(root, out):
    with (root / "labels.csv").open() as f:
        labels = {(r["clip"], r["frame"]): r for r in csv.DictReader(f)}
    data = json.loads((out / "search.json").read_text())
    with (out / "failures.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["clip", "frame", "mode", "state", "reason", "error_px", "vetoes"]
        )
        for p in data:
            r = labels[p["clip"], p["frame"]]
            if r["state"] == "unresolved":
                continue
            hit = p["best"]
            error = None
            if r["state"] in ("visible", "partial"):
                x, y = float(r["u"]), float(r["v"])
                if hit:
                    error = math.hypot(x - hit[0], y - hit[1])
                    if error <= 16:
                        continue
                    reason = "mislocalized"
                else:
                    inside = any(
                        s == -1 or (l <= x < l + s and t <= y < t + s)
                        for l, t, s in p["regions"]
                    )
                    reason = "no_output_inside" if inside else "outside_search"
            elif hit:
                reason = "negative_detection"
            else:
                continue
            writer.writerow(
                [
                    p["clip"],
                    p["frame"],
                    p["mode"],
                    r["state"],
                    reason,
                    error,
                    p["reasons"],
                ]
            )
    results = []
    for game in sorted({v["game"] for v in labels.values()}):
        for mode in sorted({p["mode"] for p in data}):
            rows = [
                p
                for p in data
                if p["mode"] == mode and labels[p["clip"], p["frame"]]["game"] == game
            ]
            if not rows:
                continue
            for tol in (8, 16, 32):
                results.append(
                    dict(
                        game=game, mode=mode, tolerance=tol, **score(rows, labels, tol)
                    )
                )
    with (out / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys())
        w.writeheader()
        w.writerows(results)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
