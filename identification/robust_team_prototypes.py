"""Opt-in team discovery prioritizing two repeatable, supported colour modes."""
from collections import defaultdict

import numpy as np

from configs import team_classification as cfg


METHODS = ("supported_pair", "supported_pair_weighted", "supported_pair_strict")
MAX_SAMPLES = 256


def discover(rows, spec, method="supported_pair", aggregation="track"):
    """Return the (2,3) HSV prototypes and retained (N,3) fit observations.

    At most one median per track or segment contributes to the fit. No truth,
    jersey number, or prediction from evaluation frames enters the selection.
    A soft local radius limits the influence of distant colour outliers.
    """
    if method not in METHODS:
        raise ValueError("Unknown supported pair policy")
    if spec[1] != "hsv":
        raise ValueError("Supported pair policies require normalized circular HSV")
    if aggregation not in ("track", "segment", "frame"):
        raise ValueError("Unknown aggregation")
    groups = defaultdict(list)
    previous, segments = {}, defaultdict(int)
    for i, row in enumerate(rows):
        v = row["vectors"][spec]
        if v is None:
            continue
        v = np.asarray(v, dtype=float)
        if v.shape != (3,) or not np.isfinite(v).all():
            raise ValueError("Expected a finite circular HSV vector")
        key = row["temp_track_id"]
        t = row["timestamp_s"]
        if aggregation == "frame":
            key = i
        elif aggregation == "segment":
            if key in previous and t-previous[key] > cfg.GAP_S:
                segments[key] += 1
            previous[key] = t
            key = key, segments[key]
        groups[key].append((v, t, float(row["active_score"]), max(row["rgb"])))
    if len(groups) > MAX_SAMPLES:
        # Equally sample track groups in chronological order.
        keys = list(groups)
        groups = {keys[i]: groups[keys[i]] for i in np.linspace(0, len(keys)-1, MAX_SAMPLES, dtype=int)}
    x = np.array([np.median([v for v, *_ in g], axis=0) for g in groups.values()]).reshape(-1,3)
    if len(x) < 4:
        return None, x
    brightness = np.array([np.median([b for _,_,_,b in g]) for g in groups.values()])
    activity = np.array([np.median([a for _,_,a,_ in g]) for g in groups.values()])
    weights = np.ones(len(x)) if method == "supported_pair" else np.clip(activity, .05, 1.)
    timestamps = sorted({t for g in groups.values() for _,t,_,_ in g})
    times = {t:i for i,t in enumerate(timestamps)}
    # Presence rows: group vs timestamp. Repetition is evaluated by co-occurrence.
    presence = np.zeros((len(x), len(times)), bool)
    for i,g in enumerate(groups.values()):
        presence[i,[times[t] for _,t,_,_ in g]] = True
    d = np.linalg.norm(x[:,None] - x, axis=2)
    best, best_score = None, -1.
    for i in range(len(x)):
        for j in range(i+1,len(x)):
            separation = d[i,j]
            if separation < max(cfg.MIN_HSV_DISTANCE, .12):
                continue
            # Narrow evidence radius for similar uniforms, cap it for unlike ones.
            radius = np.clip(.45*separation,.055,.20)
            a,b = d[i], d[j]
            u = (a<=b) & (a<radius)
            v = (b<a) & (b<radius)
            if min(u.sum(),v.sum()) < 2:
                continue
            repeat = (presence[u].any(axis=0) & presence[v].any(axis=0)).sum()
            if method == "supported_pair_strict" and repeat < 2:
                continue
            # Compact clusters covering both modes are favored, not merely the
            # largest separation or the most frequent single appearance.
            s = np.sum(weights[u] * (1 - (a[u]/radius)**2))
            t = np.sum(weights[v] * (1 - (b[v]/radius)**2))
            if min(s,t) < .75:
                continue
            score = (s+t) * (4*s*t/(s+t)**2)**.35
            score *= 0.75 + 0.25*repeat/max(1,len(times))
            if score > best_score:
                best,best_score = (u,v),score
    if best is None:
        return None,x
    centers = np.array([np.median(x[mask],axis=0) for mask in best])
    if np.linalg.norm(centers[0]-centers[1]) < cfg.MIN_HSV_DISTANCE:
        return None,x
    order = np.argsort([np.median(brightness[mask]) for mask in best])
    keep = best[0] | best[1]
    return centers[order], x[keep]
