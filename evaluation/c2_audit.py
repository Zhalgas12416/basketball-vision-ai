"""Blind C.2 sample and frozen player oracle. Read only calibration records."""

import argparse
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from evaluation import confidence as conf
from evaluation import detection_budget as budget
from evaluation.multigame import read_json, save
from evaluation.role_detector_cache import match_detections
from evaluation.role_ebard import frames_from_archive, read_frame


def sheets(out, queue, args):
    _, paths, games, _, excluded = args
    with ZipFile(paths["detection"]) as archive:
        frames = frames_from_archive(archive, games, excluded)
        for j, item in enumerate(queue):
            if j % 30 == 0:
                page = Image.new("RGB", (6 * 184, 5 * 174))
            image, _ = read_frame(
                archive, frames[item["game"], item["frame"]], Counter()
            )
            a, b, c, d = item["box"]
            side = max(165, round(1.65 * max(c - a, d - b)))
            x = max(0, min(image.width - side, round((a + c - side) / 2)))
            y = max(0, min(image.height - side, round((b + d - side) / 2)))
            tile = image.crop((x, y, x + side, y + side)).resize((170, 170))
            draw = ImageDraw.Draw(tile)
            draw.rectangle(
                [
                    (a - x) * 170 / side,
                    (b - y) * 170 / side,
                    (c - x) * 170 / side,
                    (d - y) * 170 / side,
                ],
                outline="yellow",
            )
            draw.text((1, 0), str(j), fill="white", stroke_width=2, stroke_fill="black")
            page.paste(tile, (j % 6 * 184, j % 30 // 6 * 174))
            if j % 30 == 29:
                page.save(out / f"blind{j // 30}.png")


def collect(args, exp, scale, calib):
    tables = {
        k: {tuple(x): y for x, y in v}
        for k, v in read_json(calib / "calibration_tables.json").items()
    }
    extras, misses = [], []
    totals = Counter()
    references = budget.scored_frames(args[1]["proposals"], args[3])
    cuts = exp["thresholds"]
    cache = Path(args[0]["output"]) / "detection_budget" / budget.cache_key(args[0])[0]
    breakdown = Counter()
    oracle = {str(t): Counter() for t in (0.3, 0.5, 0.75)}
    for r, (game, truth, flags, boxes) in zip(
        references, conf.frames(args, cuts), strict=True
    ):
        if r["game"] != game or r["truth"] != truth:
            raise ValueError("Frame mismatch")
        f = r["frame"]
        direct = scale / f"extra_{game}_{f}.json"
        raw = (
            read_json(direct)
            if direct.exists()
            else {m: v for m, v, t in read_json(scale / f"{game}_{f}.json")}["halves"]
        )
        halves = [{"box": v[:4], "confidence": v[4]} for v in raw]
        selected = [
            x for x in boxes if conf.calibrated(x, cuts, tables, "both") >= 0.15
        ]
        refs = np.array([t["box"] for t in truth])
        players = {i for i, t in enumerate(truth) if t["role"] == "player"}

        links = match_detections(truth, halves)
        h = {z["truth_index"] for z in links} & players
        k = {z["truth_index"] for z in match_detections(truth, selected)} & players
        totals.update(
            players=len(players), halves=len(h), calibrated=len(k), union=len(h | k)
        )
        for d in links:
            if d["truth_index"] is None:
                overlap = budget.ious(np.array(d["box"]), refs)
                extras.append(
                    {
                        "game": game,
                        "frame": f,
                        "box": d["box"],
                        "iou": float(overlap.max(initial=0)),
                        "source": "extra",
                    }
                )
        diagnostics = {
            d["truth_index"]: d
            for d in budget.diagnose(
                r, np.load(cache / f"{game}_{f}.npy", allow_pickle=False), oracle
            )
        }
        for i in sorted(players - h - k):
            diag = diagnostics[i]
            breakdown[diag["cause"]] += 1
            misses.append(
                {
                    "game": game,
                    "frame": f,
                    "box": truth[i]["box"],
                    "index": i,
                    "source": "miss",
                    "gate": diag["cause"],
                    "small": diag["small"],
                    "crowded": diag["crowded"],
                    "low_overlap": float(
                        budget.ious(refs[i], [d["box"] for d in boxes]).max(initial=0)
                    ),
                    "crop_overlap": float(
                        budget.ious(refs[i], [d["box"] for d in halves]).max(initial=0)
                    ),
                }
            )
        for name, ds in [("merged", halves + selected), ("low", boxes + halves)]:
            bb = np.unique(np.array([d["box"] for d in ds]).round(4), axis=0)
            edges = [
                np.flatnonzero(budget.ious(refs[i], bb) >= 0.5).tolist()
                for i in players
            ]
            totals[name] += budget.maximum(edges)
    if (len(extras), len(misses), totals["halves"], totals["calibrated"]) != (
        6234,
        492,
        3341,
        3009,
    ):
        raise ValueError("Unexpected replay counts")
    return extras, misses, dict(**totals, raw_oracle=oracle, breakdown=breakdown)


def prepare(out, scale, calib):
    _, exp, cohorts = conf.plan(Path("configs/confidence.json"))
    args = cohorts["calibration"]
    extras, misses, totals = collect(args, exp, scale, calib)
    rng = np.random.default_rng(12027)
    queue = [
        items[j]
        for items, n in [(extras, 240), (misses, 60)]
        for j in rng.choice(len(items), n, replace=False)
    ]
    rng.shuffle(queue)
    out.mkdir(parents=True, exist_ok=False)
    save(
        out / "population.json", {"extras": extras, "misses": misses, "totals": totals}
    )
    save(out / "key.json", queue)
    sheets(out, queue, args)
    print(totals)


def interval(count, n):
    """Wilson 95% score interval for the audited proposal share."""
    z = 1.959964
    p = count / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    span = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - span), min(1.0, mid + span)


def review(out, first, second, overrides):
    queue = read_json(out / "key.json")
    labels = ["".join(path.read_text().split()) for path in (first, second)]
    counts = Counter()
    agree = 0
    for i, (r, a, b) in enumerate(zip(queue, *labels, strict=True)):
        if a not in "SBRPLFU" or b not in "SBRPLFU":
            raise ValueError("Invalid review code")
        if r["source"] != "extra":
            continue
        agree += int(a == b)
        code = overrides.get(str(i), a if a == b else "U")
        if code not in "SBRPLFU":
            raise ValueError("Invalid adjudication")
        counts["D" if r["iou"] >= 0.5 else code] += 1
    n = counts.total()
    if n != 240:
        raise ValueError("Incomplete review")
    result = {
        "agreement": agree,
        "sample": n,
        "labels": {
            c: {"n": counts[c], "interval": interval(counts[c], n)} for c in "SBRPLFUD"
        },
    }
    save(out / "review.json", result)
    return result


def ball_report():
    """Use pinned native crops and raw decoded predictions, without training."""
    import torch

    from evaluation.ball_features import load_dataset
    from evaluation.ball_gates import PIN, ROOT, diagnose, geometry, model

    torch.set_num_threads(4)
    cache = torch.load(ROOT / "baseline.pt", map_location="cpu", weights_only=True)
    if cache["pin"] != PIN or cache["model"] != model.SHA256:
        raise ValueError("Stale ball cache")
    raw, boxes, groups = (cache[k] for k in ("raw", "boxes", "groups"))
    for (_, game, box), g, b in zip(load_dataset(), groups, boxes, strict=True):
        if game != g or box != b.tolist():
            raise ValueError("Ball crop order mismatch")
    saved = read_json(ROOT / "audit.json")
    result = {}
    for cut in (0.35, 0.05):
        report = diagnose(raw, boxes, cut)
        if report != saved[str(cut)]["all"]:
            raise ValueError("Ball replay mismatch")
        result[str(cut)] = report
    valid, iou = geometry(raw[:, None], boxes)
    valid, iou = valid[:, 0], iou[:, 0]
    cls = raw[:, :, 5:].argmax(-1) == 0
    score = raw[:, :, 4] * raw[:, :, 5]
    eligible = valid & cls
    result["oracles"] = {}
    for t in (0.3, 0.5, 0.75):
        result["oracles"][str(t)] = [
            int(((iou >= t) & mask).any(1).sum())
            for mask in (valid, eligible, eligible & (score >= 0.35))
        ]
    order = score.masked_fill(~eligible, -1).argsort(
        dim=1, descending=True, stable=True
    )
    good = ((iou >= 0.5) & eligible).gather(1, order)
    result["top_k"] = {
        str(k): int(good[:, :k].any(1).sum()) for k in (1, 5, 10, 25, 50, 100, 200, 500)
    }
    chosen = order[:, 0]
    idx = torch.arange(len(boxes))
    pos = boxes[:, 2] > 0
    predicted = eligible[idx, chosen] & (score[idx, chosen] >= 0.35)
    hits = predicted & good[:, 0]
    error = (raw[idx, chosen, :2] - boxes[:, :2] - boxes[:, 2:] / 2).norm(dim=1)
    result["false_within_12px"] = int((predicted & pos & ~hits & (error <= 12)).sum())
    result["absent"] = int((~pos).sum())
    size = boxes[:, 2:].float().mean(1)
    result["sizes"] = {}
    for lo, hi in [(0, 20), (20, 30), (30, 40), (40, 60), (60, 640)]:
        subset = pos & (size > lo) & (size <= hi)
        result["sizes"][str(hi)] = [
            int(subset.sum()),
            int((subset & hits).sum()),
            int((subset & good.any(1)).sum()),
        ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("ball")
    prep = actions.add_parser("prepare")
    prep.add_argument("scale", type=Path)
    prep.add_argument("confidence", type=Path)
    prep.add_argument("out", type=Path)
    score = actions.add_parser("review")
    for key in ("out", "first", "second", "overrides"):
        score.add_argument(key, type=Path)
    a = parser.parse_args()
    if a.action == "ball":
        print(ball_report())
    elif a.action == "prepare":
        prepare(a.out, a.scale, a.confidence)
    else:
        print(review(a.out, a.first, a.second, read_json(a.overrides)))


if __name__ == "__main__":
    main()
