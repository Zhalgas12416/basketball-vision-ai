"""Replay fixed court_02 evidence. All derived artifacts remain local."""

import csv
import itertools
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from events.ball_player_association import features
from events.possession_temporal import infer
from geometry.trajectory import reconstruct
from scripts.possession_evaluation import match, oracle, score
from scripts.possession_run import load
from scripts.timeline_run import ball_rows, peak_memory, records

RUN = Path("runs/unified_03")
OUT = Path("runs/impact")
LABELS = Path("data/annotations/court_02_possession.csv")


def inputs():
    seq, _ = load(
        SimpleNamespace(
            run=RUN,
            players=Path("runs/quality_replay_01"),
            ball=Path("runs/court_02_cascade"),
            roles=Path("data/annotations/court_02_roles.csv"),
        )
    )
    labels = {}
    for r in records(LABELS):
        fid = int(r["frame_id"])
        if r["clip_id"] != "court_02" or fid in labels or not 416 <= fid <= 1015:
            raise ValueError("Invalid reference")
        labels[fid] = r
    if [f["frame_id"] for f in seq] != list(range(416, 1016)) or any(
        a["timestamp_s"] >= b["timestamp_s"] for a, b in itertools.pairwise(seq)
    ):
        raise ValueError("Unaligned sequence")
    return seq, labels


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)


def assess(name, frames, labels, feature="chest", policy="time"):
    out = infer(frames, feature, policy)
    s = score(frames, out, labels)
    keys = [
        "n",
        "positives",
        "exact",
        "wrong",
        "exact_with_grace",
        "wrong_with_grace",
        "jersey_exact",
        "switches",
        "fragments",
        "longest_s",
        "f1",
    ]
    return {"case": name, **{k: s[k] for k in keys}}, out


def evaluate_oracles(test, labels):
    rows = []
    for mode in ("", "ball", "player", "ball_player"):
        seq = oracle(test, labels, mode)
        metrics, out = assess(mode or "cached", seq, labels)
        metrics["wrong_owner_on_control"] = sum(
            o["state"] == "PLAYER_CONTROL"
            and l["state"] == "CONTROL"
            and match(f, l) != o["controller"]
            for f, o in zip(seq, out, strict=True)
            if (l := labels.get(f["frame_id"]))
        )
        metrics["false_control"] = metrics["wrong"] - metrics["wrong_owner_on_control"]
        rows.append(metrics)
    if [(r["exact"], r["wrong"]) for r in rows] != [
        (16, 0),
        (18, 16),
        (17, 0),
        (46, 8),
    ]:
        raise ValueError("Legacy oracle comparison drifted")
    write("oracle_comparison.csv", rows)
    ablations = []
    for mode in ("", "ball", "player", "ball_player"):
        for feature in ("chest", "box", "hand", "uncertainty", "velocity"):
            ablations.append(
                assess(
                    (mode or "cached") + "_" + feature,
                    oracle(test, labels, mode),
                    labels,
                    feature,
                )[0]
            )
    write("component_ablation.csv", ablations)
    return rows


def observations(frames, name):
    from hashlib import sha256

    directory = Path("runs/impact_cuda")
    meta = json.loads((directory / f"{name}.json").read_text())
    path = directory / f"{name}.csv"
    if meta["csv_sha256"] != sha256(path.read_bytes()).hexdigest():
        raise ValueError("Detector digest mismatch")
    data = []
    for f, r in zip(frames, records(path), strict=True):
        if (
            int(r["frame_id"]) != f["frame_id"]
            or abs(float(r["timestamp_s"]) - f["timestamp_s"]) > 1e-6
        ):
            raise ValueError("Frame drift")
        if not r["score"]:
            data.append([np.nan, np.nan, 0.0])
            continue
        a, b, c, d, s = [float(r[k]) for k in ("x1", "y1", "x2", "y2", "score")]
        if not (0 <= a < c <= 2880 and 0 <= b < d <= 1800 and 0.01 <= s <= 1):
            raise ValueError("Invalid detection")
        data.append([(a + c) / 2, (b + d) / 2, s])
    return np.array(data), meta


def measured(frames, labels, raw=False):
    from itertools import groupby

    errs = []
    for f in frames:
        l = labels.get(f["frame_id"], {})
        if not l.get("u"):
            continue
        x, y = (f["raw_u"], f["raw_v"]) if raw else (f["u"], f["v"])
        errs.append(
            np.hypot(x - float(l["u"]), y - float(l["v"])) if x is not None else np.nan
        )
    a = np.array(errs)
    n = int(np.isfinite(a).sum())
    hits = int((a <= 16).sum())
    gap = max(
        (
            len(list(g))
            for missing, g in groupby(
                f["raw_u" if raw else "u"] is None for f in frames
            )
            if missing
        ),
        default=0,
    )
    return {
        "points": len(a),
        "covered": n,
        "hits": hits,
        "misplaced": n - hits,
        "hit_fraction": hits / len(a) if len(a) else None,
        "localized_given_present": hits / n if n else None,
        "median_px": float(np.nanmedian(a)) if n else None,
        "max_gap_frames": gap,
    }


def replay(frames, data, t, method, options):
    z = data[:, :2].copy()
    z[data[:, 2] < t] = np.nan
    stamps = np.array([f["timestamp_s"] for f in frames])
    result = reconstruct(stamps, z, method, **options)
    seq = [
        (
            [],
            SimpleNamespace(
                clip_id=f["clip_id"],
                frame_id=f["frame_id"],
                timestamp_s=f["timestamp_s"],
                source="impact",
                confidence=float(p),
            ),
        )
        for f, p in zip(frames, data[:, 2], strict=True)
    ]
    return features(
        [{**f, **r} for f, r in zip(frames, ball_rows(seq, z, result), strict=True)]
    )


def comparisons(fs, labels):
    opts = json.loads((RUN / "trajectory_metrics.json").read_text())["tuning"][0][
        "options"
    ]
    results = []
    for name in ("original", "frozen", "deep"):
        data, meta = observations(fs, name)
        thresholds = [0.35]
        if name == "original":
            # Break equal calibration hit-minus-misplacement scores toward higher confidence.
            def utility(t, data=data):
                r = measured(replay(fs[:172], data[:172], t, "raw", opts), labels)
                return r["hits"] - r["misplaced"], t

            thresholds.append(
                max(
                    (0.01, 0.05, 0.10, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5),
                    key=utility,
                )
            )
        for j, t in enumerate(thresholds):
            for method in ("raw", "gap_ca"):
                start = perf_counter()
                seq = replay(fs[172:], data[172:], t, method, opts)
                m, _ = assess(name + ("_calibrated" if j else ""), seq, labels)
                improved = recovered(seq, "player_id")
                improved_m, _ = assess(name, improved, labels)
                control = measured(
                    [
                        f
                        for f in seq
                        if labels.get(f["frame_id"], {}).get("state") == "CONTROL"
                    ],
                    labels,
                )
                results.append(
                    {
                        **m,
                        "recovered_exact": improved_m["exact"],
                        "recovered_wrong": improved_m["wrong"],
                        "control_hits": control["hits"],
                        "control_covered": control["covered"],
                        "threshold": t,
                        "method": method,
                        "replay_ms": 1000 * (perf_counter() - start),
                        **measured(seq, labels),
                        "inference_s_600": meta["seconds"],
                        "allocated_mib": meta["peak_mib"],
                        "reserved_mib": meta["reserved_mib"],
                    }
                )
    write("detector_comparison.csv", results)
    return results


def owner_audit(test, labels):
    rows = []
    for f in test:
        fid = f["frame_id"]
        label = labels.get(fid, {})
        if label.get("state") != "CONTROL":
            continue
        pid = match(f, label)
        geom = match(
            dict(f, people=[dict(p, team=None, official=False) for p in f["people"]]),
            label,
        )
        rows.append(
            {
                "frame_id": fid,
                "owner": pid,
                "geometry_only": geom,
                "ball": f["u"] is not None,
                "direct": f["accepted"],
                "uncertainty": label["uncertainty"],
            }
        )
    write("owner.csv", rows)
    return rows


def recovered(test, key):
    import pyarrow.parquet as pq

    by_id = {
        f["frame_id"]: dict(f, people=[p for p in f["people"] if p["official"]])
        for f in test
    }
    for row in pq.read_table(
        "runs/recovery_verified/player_tracks_improved.parquet"
    ).to_pylist():
        if row["frame_id"] not in by_id:
            continue
        f = by_id[row["frame_id"]]
        if (
            row["clip_id"] != f["clip_id"]
            or abs(row["timestamp_s"] - f["timestamp_s"]) > 1e-6
        ):
            raise ValueError("Player cache drift")
        f["people"].append(
            {
                "id": row[key],
                "temp": row["temp_track_id"],
                "official": False,
                "team": row["team"],
                "box": [row[k] for k in ("x1", "y1", "x2", "y2")],
            }
        )
    return features(list(by_id.values()))


def coverage(frames, labels):
    from adapters.player_recovery import iou

    truth = {
        int(r["frame_id"]): [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
        for r in records(Path("data/annotations/recovery_people.csv"))
        if r["subject"] == "A#2"
    }
    ids = []
    for f in frames:
        fid = f["frame_id"]
        if labels.get(fid, {}).get("state") != "CONTROL":
            continue
        matches = [
            (iou(p["box"], truth[fid]), p["id"])
            for p in f["people"]
            if not p["official"]
        ]
        overlap, pid = max(matches, default=(0, None))
        ids.append(pid if overlap >= 0.5 else None)
    return {
        "box_hits": sum(bool(x) for x in ids),
        "id_hits": ids.count("A#2"),
        "id_switches": sum(
            bool(a and b and a != b) for a, b in itertools.pairwise(ids)
        ),
        "track_fragments": max(
            0, sum(bool(x and not y) for x, y in zip(ids, [None] + ids)) - 1
        ),
    }


def paired(test, labels):
    rows = []
    for tag, seq in [
        ("legacy", test),
        ("recovered", recovered(test, "player_id")),
        ("live_id", recovered(test, "live_id")),
    ]:
        metrics = coverage(seq, labels)
        for mode in ("", "ball"):
            m, _ = assess(
                tag + ("_ref_ball" if mode else ""), oracle(seq, labels, mode), labels
            )
            rows.append({**m, **metrics})
    write("tracking.csv", rows)
    return rows


def diagnostics(fs, labels, tracking, noise):
    import av
    from PIL import Image, ImageDraw, ImageFont

    data, _ = observations(fs, "deep")
    canvas = Image.new("RGB", (1140, 810), "#f3f6fa")
    pen = ImageDraw.Draw(canvas)
    ink = "#163049"
    green = "#007e78"
    red = "#ba3d2c"

    def text(x, y, s, size=20, color=ink):
        pen.text((x, y), s, fill=color, font=ImageFont.truetype("arial.ttf", size))

    text(
        34, 22, "Court 02    /    A#2 control interval    /    60 annotated frames", 27
    )
    text(34, 79, "Native ball error (px)    |    Missing measurements leave gaps")
    text(35, 114, "Cascade", 18, green)
    text(145, 114, "Deeper detector", 18, red)
    for e in (0, 100, 200, 300, 400):
        y = 315 - e * 0.4
        pen.line((90, y, 1060, y), fill="#cbd5df")
        text(42, y - 10, str(e), 16)
    for i in range(610, 670):
        f = fs[i - 416]
        x = 95 + (i - 610) * 16
        if i % 10 == 0 or i == 669:
            text(x - 12, 322, str(i), 16)
        for u, v, color in [(f["raw_u"], f["raw_v"], green), (*data[i - 416, :2], red)]:
            if u is None or (color == red and data[i - 416, 2] < 0.35):
                continue
            y = 315 - 0.4 * np.hypot(
                u - float(labels[i]["u"]), v - float(labels[i]["v"])
            )
            pen.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
    text(34, 375, "Correct controller frames", 22)
    text(612, 375, "Synthetic errors    /    Mean wrong calls", 22)
    for j, (r, label) in enumerate(
        zip(
            tracking,
            ["Legacy", "Legacy + ref ball", "Recovered", "Recovered + ref ball"],
        )
    ):
        y = 435 + j * 65
        text(34, y, label)
        end = 250 + 4 * r["exact"]
        pen.rectangle((250, y, end, y + 24), green)
        text(end + 8, y, str(r["exact"]))
    for j, case in enumerate(("random_gap", "block_gap", "id_switch", "stationary")):
        values = [r["wrong"] for r in noise if r["case"] == case and r["level"] == 18]
        y = 435 + j * 65
        text(612, y, case.replace("_", " "))
        end = 780 + 10 * np.mean(values)
        pen.rectangle((780, y, end, y + 24), red)
        text(end + 8, y, f"{np.mean(values):.1f}")
    text(
        34,
        730,
        "Left: 60 control frames. Right: 18 frames perturbed per trial, 10 seeds, 219 scored frames.",
        18,
    )
    text(
        34,
        761,
        "Reference inputs are partial. This single interval cannot estimate performance across games.",
        18,
    )
    canvas.save(OUT / "impact.png")
    rec = {f["frame_id"]: f for f in recovered(fs[172:], "player_id")}
    canvas = Image.new("RGB", (1710, 675), ink)
    pen = ImageDraw.Draw(canvas)
    text(
        25,
        15,
        "Green circle = reference ball       Red cross = deeper detector       Cyan box = recovered A#2",
        28,
        "white",
    )
    with av.open("data/raw_clips/training recording 2.mov") as src:
        for i, frame in enumerate(src.decode(video=0)):
            if i not in (626, 645, 669):
                continue
            left = (626, 645, 669).index(i) * 570
            canvas.paste(frame.to_image().crop((1070, 425, 1640, 990)), (left, 60))
            for p in rec[i]["people"]:
                if p["id"] == "A#2":
                    x, y, a, b = p["box"]
                    pen.rectangle(
                        (left + x - 1070, y - 365, left + a - 1070, b - 365),
                        outline="cyan",
                        width=3,
                    )
            x = left + float(labels[i]["u"]) - 1070
            y = float(labels[i]["v"]) - 365
            pen.ellipse((x - 21, y - 21, x + 21, y + 21), outline="lime", width=3)
            u, v, s = data[i - 416]
            if s >= 0.35:
                for a in (-15, 15):
                    pen.line(
                        (left + u - 1085, v - 365 + a, left + u - 1055, v - 365 - a),
                        fill="red",
                        width=5,
                    )
            text(left + 15, 637, f"Frame {i}    |    Score {s:.2f}", 22, "white")
            if i == 669:
                break
    canvas.save(OUT / "failures.png")


def main():
    from evaluation.impact_noise import sweep

    start = perf_counter()
    OUT.mkdir(exist_ok=True)
    frames, labels = inputs()
    test = features(frames[172:])
    rows = evaluate_oracles(test, labels)
    owner_audit(test, labels)
    tracking = paired(test, labels)
    rec = recovered(test, "player_id")
    gaps = []
    for scope in ("all", "control"):
        subset = {
            f["frame_id"]: labels[f["frame_id"]]
            for f in test
            if f["u"] is None
            and f["frame_id"] in labels
            and labels[f["frame_id"]]["u"]
            and (scope == "all" or labels[f["frame_id"]]["state"] == "CONTROL")
        }
        row, _ = assess(scope, oracle(rec, subset, "ball"), labels)
        gaps.append({**row, "inserted": len(subset)})
    write("gap_oracle.csv", gaps)
    thresholds = []
    for name in ("original", "frozen", "deep"):
        data, _ = observations(frames, name)
        for t in (0.01, 0.05, 0.19, 0.35):
            segment = replay(frames[194:254], data[194:254], t, "raw", {})
            thresholds.append(
                {"case": name, "threshold": t, **measured(segment, labels)}
            )
    write("control_thresholds.csv", thresholds)
    comparisons(frames, labels)
    noise = sweep(test, labels)
    write("error_sensitivity.csv", noise)
    diagnostics(frames, labels, tracking, noise)
    info = {
        "frames": len(frames),
        "interaction": rows[3]["exact"]
        - rows[2]["exact"]
        - rows[1]["exact"]
        + rows[0]["exact"],
        "analysis_seconds": perf_counter() - start,
        "analysis_peak_mib": peak_memory(),
        "cached": measured(test, labels),
        "cached_control": measured(
            [
                f
                for f in test
                if labels.get(f["frame_id"], {}).get("state") == "CONTROL"
            ],
            labels,
        ),
    }
    (OUT / "ledger.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    main()
