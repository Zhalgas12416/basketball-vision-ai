"""C.2L offline masked player-coordinate audit for one pinned C.2K artifact."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from evaluation.court_audit import digest

PIN = "1ab26abf1a557105283d24b06a089c3baed64433a97275e695691c726371c32f"


def read(path):
    if digest(path) != PIN:
        raise ValueError("Unexpected C.2K digest")
    t = pq.read_table(
        path, columns=["frame", "wall_ms", "period", "stopped", "players"]
    ).combine_chunks()
    people = t["players"].chunk(0)
    i = pc.list_parent_indices(people).to_numpy()
    p = pc.list_flatten(people)

    def column(k):
        return p.field(k).to_numpy(zero_copy_only=False)

    d = {
        "frame": t["frame"].to_numpy()[i],
        "ms": t["wall_ms"].to_numpy()[i],
        "period": t["period"].to_numpy()[i],
        "running": ~t["stopped"].to_numpy()[i],
        "id": column("id"),
        "team": column("team"),
        "detected": column("detected"),
        "xy": np.column_stack([column("x_m"), column("y_m")]),
    }
    order = np.lexsort((d["frame"], d["id"]))
    return {k: v[order] for k, v in d.items()}


def runs(mask, edges):
    # Inclusive starts and ends. edges[i] connects rows i and i+1.
    start = np.flatnonzero(mask & ~np.r_[False, edges & mask[:-1]])
    end = np.flatnonzero(mask & ~np.r_[edges & mask[1:], False])
    return start, end


def provider_runs(d, edges, valid):
    # Do not split a run at a clock stop to make its pieces look short.
    a, b = runs(~d["detected"], edges)
    lengths = b - a + 1
    endpoints = np.r_[False, edges & valid[:-1]][a] & np.r_[edges & valid[1:], False][b]
    invalid = np.r_[0, np.cumsum(~d["running"] | ~np.isfinite(d["xy"]).all(axis=1))]
    bracket = endpoints & (invalid[b + 1] == invalid[a])
    short = bracket & (lengths <= 5)
    hist = np.bincount(lengths)
    return {
        "runs": len(a),
        "samples": int(lengths.sum()),
        "bracketed": int(bracket.sum()),
        "short": int((lengths <= 5).sum()),
        "short_bracketed": int(short.sum()),
        "short_bracketed_samples": int(lengths[short].sum()),
        "fraction_all_runs": float(short.mean()) if len(a) else None,
        "histogram": {str(i): int(hist[i]) for i in np.flatnonzero(hist)},
        "length_frames": dict(
            zip(
                ["median", "p90", "p95", "max"],
                np.percentile(lengths, [50, 90, 95, 100]).tolist(),
            )
        )
        if len(a)
        else None,
    }


def select(d):
    finite = np.isfinite(d["xy"]).all(axis=1)
    valid = d["detected"] & finite & d["running"]
    edges = (
        (np.diff(d["id"]) == 0)
        & (np.diff(d["team"]) == 0)
        & (np.diff(d["period"]) == 0)
        & (np.diff(d["frame"]) == 1)
        & (np.diff(d["ms"]) == 40)
    )
    a, b = runs(valid, edges)
    n = b - a + 1
    starts = [i for left, right in zip(a, b) for i in range(left, right - 5, 7)]
    w = np.asarray(starts, dtype=int)[:, None] + np.arange(7)
    c = {
        "rows": len(valid),
        "extrapolated": int((~d["detected"]).sum()),
        "stopped_detected": int((d["detected"] & ~d["running"]).sum()),
        "nonfinite_running_detected": int(
            (d["detected"] & d["running"] & ~finite).sum()
        ),
        "valid": int(valid.sum()),
        "segments": len(a),
        "eligible_starts": int(np.maximum(n - 6, 0).sum()),
        "selected": len(w),
        "hidden": len(w) * 5,
        "unused_detected_running": int(valid.sum() - 7 * len(w)),
    }
    return w, c, provider_runs(d, edges, valid)


def predict(t, left, right):
    """Batch equivalent of geometry.trajectory linear position step, in metres."""
    f = (t[:, 1:-1] - t[:, :1]) / (t[:, -1:] - t[:, :1])
    linear = left[:, None] + f[:, :, None] * (right - left)[:, None]
    return np.broadcast_to(left[:, None], linear.shape), linear


def stats(x):
    median, p90, p95 = np.percentile(x, [50, 90, 95])
    return {
        "mean": float(x.mean()),
        "median": float(median),
        "p90": float(p90),
        "p95": float(p95),
        "max": float(x.max()),
        "within_half": float((x <= 0.5).mean()),
    }


def compare(errors):
    result = {"windows": len(errors["hold"]), "samples": errors["hold"].size}
    for k, x in errors.items():
        result[k] = {
            "positions": stats(x),
            "window_mean": stats(x.mean(axis=1)),
            "window_max": stats(x.max(axis=1)),
        }
    result["linear_minus_hold_m"] = {
        kind: {
            k: result["linear"][kind][k] - result["hold"][kind][k]
            for k in ("median", "p95")
        }
        for kind in result["linear"]
    }
    delta = errors["linear"] - errors["hold"]
    result["paired_error_delta_m"] = {
        "median": float(np.median(delta)),
        "p95": float(np.percentile(delta, 95)),
    }
    return result


def evaluate(d):
    w, c, provider = select(d)
    report = {"selection": c, "provider": provider, "pass": False}
    if not len(w):
        return report
    t = d["ms"][w]
    # Independent audit of all seven rows before any prediction.
    ok = np.all(np.diff(t) == 40, axis=1) & np.all(np.diff(d["frame"][w]) == 1, axis=1)
    for k in ("id", "period", "team"):
        ok &= np.all(d[k][w] == d[k][w[:, :1]], axis=1)
    ok &= (d["running"][w] & d["detected"][w]).all(axis=1) & np.isfinite(
        d["xy"][w]
    ).all(axis=(1, 2))
    c["violations"] = int((~ok).sum())
    if not ok.all() or np.unique(w).size != w.size:
        raise ValueError(f"Illegal bridge or reused observation: {c}")
    left, right = d["xy"][w[:, 0]], d["xy"][w[:, -1]]
    hold, line = predict(t, left, right)
    truth = d["xy"][w[:, 1:-1]]
    errors = {
        k: np.linalg.norm(x - truth, axis=2)
        for k, x in (("hold", hold), ("linear", line))
    }
    speed = np.linalg.norm(right - left, axis=1) * 1000 / (t[:, -1] - t[:, 0])
    report["pooled"] = compare(errors)
    for key, group in [
        ("player", d["id"][w[:, 0]]),
        ("period", d["period"][w[:, 0]]),
        (
            "speed_mps",
            np.array(["[0,1)", "[1,3)", "[3,inf)"])[np.digitize(speed, [1, 3])],
        ),
    ]:
        report[key] = {
            str(v): compare({k: x[group == v] for k, x in errors.items()})
            for v in np.unique(group)
        }
    report["pass"] = (
        len(w) >= 100 and report["pooled"]["linear"]["positions"]["p95"] <= 0.5
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = evaluate(read(args.cache))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="\n") as out:
        json.dump(
            {"input_sha256": PIN, **report},
            out,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    print(report["selection"], report["pass"], digest(args.output))
