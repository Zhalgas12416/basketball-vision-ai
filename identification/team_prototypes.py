"""Unsupervised calibration followed by clip-local team evidence and voting."""
from collections import defaultdict
from itertools import groupby

import numpy as np
from configs import team_classification as cfg

from identification.team_clustering import distances, fit
from identification.team_temporal import Temporal, align
from identification.teams import cluster_teams
from identification.uniform_features import region_box


def discover(rows, spec, method, aggregation):
    groups = defaultdict(list)
    previous, segments = {}, defaultdict(int)
    for i, row in enumerate(rows):
        v = row["vectors"][spec]
        if v is not None:
            key = row["temp_track_id"]
            if aggregation == "frame":
                key = i
            elif aggregation == "segment":
                t = row["timestamp_s"]
                if key in previous and t-previous[key] > cfg.GAP_S:
                    segments[key] += 1
                previous[key] = t
                key = key, segments[key]
            groups[key].append((v, max(row["rgb"])))
    samples = np.array([np.median([v for v, _ in g], axis=0) for g in groups.values()])
    centers = fit(samples, method)
    if (centers is not None and spec[1]=="hsv" and
            np.linalg.norm(centers[1]-centers[0]) < cfg.MIN_HSV_DISTANCE):
        return None, samples
    if centers is None:
        return None, samples
    # Anchor A to the kit with lower median HSV value, without consulting labels.
    brightness = np.array([np.median([b for _, b in g]) for g in groups.values()])
    membership = distances(samples, centers).argmin(axis=1)
    if np.bincount(membership, minlength=2).min() < 2:
        return None, samples
    order = np.argsort([np.median(brightness[membership == i]) for i in range(2)])
    return centers[order], samples


def classify(rows, *, region="central", space="hsv", method="robust", metric="euclidean",
             temporal="decay", threshold=.65, gate=True, aggregation="track", adapt=False, minimum=0., discover_fn=discover):
    """One chronological clip. Fit only flagged observations, never reference columns."""
    spec = region, space
    calibration = [r for r in rows if r["calibration"] and ((r["active"] and r["active_score"] >= minimum) or not gate)]
    centers, samples = discover_fn(calibration, spec, method, aggregation)
    version = int(centers is not None)
    history = Temporal(temporal, gap_s=cfg.GAP_S, window_s=cfg.WINDOW_S, half_life_s=cfg.HALF_LIFE_S)
    updates = defaultdict(dict)
    last = max((r["timestamp_s"] for r in calibration), default=0.)
    result = []
    for time, group in groupby(rows, lambda r:r["timestamp_s"]):
        group = list(group)
        usable = [r for r in group if r["vectors"][spec] is not None and (not gate or r["active"])]
        evidence = {}
        if centers is not None and usable:
            X = np.stack([r["vectors"][spec] for r in usable])
            D = distances(X, centers, metric, samples)
            separation = distances(centers, centers, metric, samples)[0,1]
            for r, v, (a,b) in zip(usable, X, D):
                if separation < 1e-6 or min(a,b) > cfg.MAX_RELATIVE_DISTANCE*separation:
                    continue
                # Relative distance score in [0,1]. Reliability is evaluated separately.
                p = float(b/max(a+b, 1e-12))
                evidence[r["temp_track_id"]] = p
                if adapt and time > last and max(p,1-p) >= cfg.UPDATE_SCORE:
                    updates[int(p<.5)][r["temp_track_id"]] = v
        for row in group:
            key = row["temp_track_id"]
            vector = row["vectors"][spec]
            p, reason = history.update(key,time,evidence.get(key))
            conf = max(p,1-p) if p is not None else 0.
            if gate and not row["active"]:
                state, reason, p, conf = "NONPLAYER", row["active_reason"], None, 0.
            elif p is None:
                state = "UNKNOWN"
                if centers is None:
                    reason = "no_prototypes"
                elif vector is None:
                    reason = "invalid_region"
                elif key not in evidence:
                    reason = "out_of_distribution"
            elif conf < threshold:
                state = "AMBIGUOUS"
                reason = "low_margin_" + reason
            else:
                state = "A" if p>.5 else "B"
            result.append(dict(row, team=state, p_a=p, confidence=conf, reason=reason,
                               alternative=None if p is None else 1-conf,
                               margin=None if p is None else 2*conf-1,
                               evidence=evidence.get(key), version=version,
                               region=region_box(row["box"],region),
                               feature=None if vector is None else vector.tolist(),
                               prototypes=None if centers is None else centers.tolist()))
        if adapt and time-last >= cfg.UPDATE_INTERVAL_S and centers is not None:
            if min(len(updates[i]) for i in range(2)) >= cfg.MIN_UPDATE_SAMPLES:
                candidate = np.stack([np.median(list(updates[i].values()),axis=0) for i in range(2)])
                new = align(centers,candidate)
                if not np.array_equal(new,centers):
                    centers = (1-cfg.UPDATE_WEIGHT)*centers+cfg.UPDATE_WEIGHT*new
                    version += 1
            updates.clear()
            last = time
    return result


def baseline(rows):
    samples = defaultdict(list)
    for r in rows:
        if r["baseline"] is not None:
            samples[r["temp_track_id"]].append(r["baseline"])
    teams = cluster_teams(samples)
    return [dict(r, team=teams.get(r["temp_track_id"],{}).get("team") or "UNKNOWN",
                 confidence=teams.get(r["temp_track_id"],{}).get("agreement") or 0.,
                 p_a=None) for r in rows]
