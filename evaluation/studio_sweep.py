"""Select basketball search settings without using final-game labels for tuning."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from evaluation import ball_search_score
from evaluation.studio_detect import REGIONS, verified
from evaluation.threshold_replay import digest

LAYOUTS = {
    "full": (0,),
    "wide": (1, 2),
    "tiles": tuple(range(3, 9)),
    "all": tuple(range(9)),
}
POLICIES = (*LAYOUTS, "cascade", "tiles_change", "agreement")
CUTS = tuple(i / 20 for i in range(1, 19))


def select(hits, mode, cut, moving):
    """Return the unmodified winning detection and indices actually requested."""
    if mode == "cascade":
        used = ()
        for name in ("full", "wide", "tiles"):
            best, indices = select(hits, name, cut, moving)
            used += indices
            if best:
                return best, used
        return None, used
    indices = LAYOUTS[{"tiles_change": "tiles", "agreement": "all"}.get(mode, mode)]
    valid = [
        hits[i]
        for i in indices
        if hits[i] and hits[i][2] >= cut and (mode != "tiles_change" or moving[i])
    ]
    if mode == "agreement":
        # Prefer the point with most nearby corroborating views, then confidence.
        def rank(p):
            return sum(math.dist(p[:2], q[:2]) <= 16 for q in valid), p[2]

        return max(valid, key=rank, default=None), indices
    return max(valid, key=lambda p: p[2], default=None), indices


def changes(root, raw):
    """Same intensity change test as B.1, on adjacent sampled observations."""
    prev = None
    last = None
    for clip, frame, hits, _ in raw:
        img = np.load(root / clip / (frame + ".npy"), allow_pickle=False)
        gray = cv2.cvtColor(cv2.resize(img, (480, 270)), cv2.COLOR_BGR2GRAY)
        flags = [True] * len(hits)
        if clip == last:
            diff = cv2.absdiff(gray, prev)
            for i, p in enumerate(hits):
                if p:
                    u, v = np.clip(np.int32(np.array(p[:2]) / 4), 4, [476, 266])
                    flags[i] = bool(diff[v - 4 : v + 4, u - 4 : u + 4].mean() >= 8)
        yield flags
        last, prev = clip, gray


def group_data(rows, raw, flags):
    groups = {name: {} for name in ("dev", "validation", "test")}
    source_groups = {}
    clip_sources = {}
    for row, obs, moving in zip(rows, raw, flags, strict=True):
        source, group = row["source"], row["split"]
        if (
            source_groups.setdefault(source, group) != group
            or clip_sources.setdefault(row["clip"], source) != source
        ):
            raise ValueError("Source or clip leakage")
        # All measured diameters excluded, including incidental mouse drags.
        groups[group].setdefault(source, []).append(
            (dict(row, diameter=None), obs, moving)
        )
    if not all(groups.values()):
        raise ValueError("Need distinct development, validation and test games")
    return groups


def predictions(items, mode, cut):
    records = []
    labels = {}
    for row, (clip, frame, hits, times), moving in items:
        best, used = select(hits, mode, cut, moving)
        records.append(
            {
                "clip": clip,
                "frame": frame,
                "best": best,
                "regions": [REGIONS[i] for i in used],
                "ms": sum(times[i] for i in used),
            }
        )
        labels[clip, frame] = row
    return records, labels


def metrics(items, mode, cut, tol=16):
    records, labels = predictions(items, mode, cut)
    result = ball_search_score.score(records, labels, tol)
    result["calls_per_frame"] = result["calls"] / len(items)
    return result


def rank(games, mode, cut):
    m = [metrics(items, mode, cut) for items in games.values()]
    return {
        "mode": mode,
        "cut": cut,
        "macro_f1": sum(v["f1"] or 0 for v in m) / len(m),
        "cost": sum(v["calls_per_frame"] for v in m) / len(m),
    }


def tune(dev, validation):
    # One cutoff per family on development. Only these finalists see validation.
    trials = []
    finalists = []
    for mode in POLICIES:
        sweep = [rank(dev, mode, q) for q in CUTS]
        trials.extend(sweep)
        winner = max(sweep, key=lambda v: (v["macro_f1"], -v["cost"], v["cut"]))
        finalists.append(rank(validation, mode, winner["cut"]))
    best = max(finalists, key=lambda v: (v["macro_f1"], -v["cost"], v["cut"]))
    return {"dev": trials, "validation": finalists, "winner": best}


def report(games, lock):
    items = [item for game in games.values() for item in game]
    best = lock["winner"]
    tile = next(v for v in lock["validation"] if v["mode"] == "tiles")
    checks = {
        "full35": ("full", 0.35),
        "wide35": ("wide", 0.35),
        "tiles35": ("tiles", 0.35),
        "tiles_tuned": ("tiles", tile["cut"]),
        "selected35": (best["mode"], 0.35),
        "selected": (best["mode"], best["cut"]),
    }
    result = {}
    for name, (mode, q) in checks.items():
        m = {str(t): metrics(items, mode, q, t) for t in (8, 16, 32)}
        states = {}
        for state in ("visible", "partial", "occluded", "absent"):
            subset = [entry for entry in items if entry[0]["state"] == state]
            if subset:
                stat = metrics(subset, mode, q)
                states[state] = [len(subset), stat["tp"], stat["fp"]]
        result[name] = {"mode": mode, "cut": q, "counts_hits_fp": states, "metrics": m}
    return result


def paired_intervals(games, selected):
    """Resample whole clips within this test set. Intervals do not cover game variation."""
    by_clip = {}
    for data in games.values():
        for item in data:
            by_clip.setdefault(item[0]["clip"], []).append(item)
    idx = np.random.default_rng(42).integers(len(by_clip), size=(5000, len(by_clip)))

    def draws(mode, cut):
        stats = [metrics(chunk, mode, cut) for chunk in by_clip.values()]
        counts = np.array([[s["tp"], s["fp"], s["fn"]] for s in stats])
        tp, fp, fn = counts[idx].sum(axis=1).T
        with np.errstate(invalid="ignore"):
            return 2 * tp / (2 * tp + fp + fn)

    a = draws(selected["mode"], selected["cut"])
    return {
        name: np.nanpercentile(x, [2.5, 97.5]).tolist()
        for name, x in [
            ("selected_f1", a),
            ("delta_vs_tiles35", a - draws("tiles", 0.35)),
        ]
    }


def run(root, out, cuda, final):
    rows, raw = verified(root, out, cuda)
    groups = group_data(rows, raw, changes(root, raw))
    path = out / "selection.json"
    stamp = [
        digest(p)
        for p in (
            root / "labels.csv",
            out / "complete.json",
            Path(__file__),
            Path(ball_search_score.__file__),
        )
    ]
    if final:
        lock = json.loads(path.read_text())
        if lock["stamp"] != stamp:
            raise ValueError("Data, code or predictions changed since selection")
        results = report(groups["test"], lock)
        results["paired_clip_intervals"] = paired_intervals(
            groups["test"], lock["winner"]
        )
        with (out / "test.json").open("x") as f:
            json.dump(results, f, indent=2, allow_nan=False)
        print(results["selected"]["metrics"]["16"])
    else:
        lock = tune(groups["dev"], groups["validation"])
        lock["stamp"] = stamp
        lock["checks"] = report(groups["validation"], lock)
        with path.open("x") as f:
            json.dump(lock, f, indent=2, allow_nan=False)
        print(lock["validation"], lock["winner"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--final", action="store_true")
    a = p.parse_args()
    run(a.root, a.out, a.cuda, a.final)
