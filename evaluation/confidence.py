"""Development and calibration only. Never decode the final split here."""

import csv
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from adapters import yolox
from configs import config
from evaluation import detection_budget as budget
from evaluation.multigame import check_groups, git, read_json, save
from evaluation.role_detector_cache import match_detections
from evaluation.team_cache import digest

SPLITS = ("development", "calibration")


def plan(path):
    experiment = read_json(path)
    if (
        set(experiment) != {"base", "version", "sha256", "thresholds", "target"}
        or experiment["version"] != 1
        or set(experiment["sha256"]) != set(SPLITS)
    ):
        raise ValueError("Invalid confidence experiment")
    cuts = experiment["thresholds"]
    if (
        sorted(set(cuts), reverse=True) != cuts
        or not all(0 < t <= 1 for t in cuts)
        or config.PERSON_MIN_SCORE not in cuts
        or not 0 < experiment["target"] <= 1
    ):
        raise ValueError("Invalid cutoffs")
    cfg = read_json(path.parent / experiment["base"])
    root = Path(cfg["root"]).expanduser()
    folder = (root / cfg["proposals"]).parent
    archive = root / cfg["detection"]
    manifest = folder / "manifest.json"
    if (
        digest(manifest) != cfg["sha256"]["manifest"]
        or digest(archive) != cfg["sha256"]["detection"]
    ):
        raise ValueError("Input changed")
    m = read_json(manifest)
    check_groups(m["games"])
    if (
        m["detector_sha256"] != yolox.SHA256
        or m["person_threshold"] != config.PERSON_MIN_SCORE
        or m["nms_iou"] != config.NMS_IOU
        or m["match_iou"] != 0.5
    ):
        raise ValueError("Changed detector or scoring")
    yolox.verify_model()
    cohorts = {}
    for name in SPLITS:
        records = folder / (name + ".jsonl")
        sha = experiment["sha256"][name]
        if digest(records) != sha:
            raise ValueError("Changed proposals")
        groups = set(m["games"][name])
        excluded = m["excluded_calibration_frames"] if name == "development" else {}
        skip = 0 if excluded else 2
        data = {**cfg, "sha256": {**cfg["sha256"], "proposals": sha}}
        cohorts[name] = (
            data,
            {"detection": archive, "proposals": records},
            groups,
            skip,
            excluded,
        )
    return cfg, experiment, cohorts


def flags(boxes, scale):
    """Native xyxy boxes (N,4) -> flags (N,2). Never mix reference and proposal flags."""
    boxes = np.asarray(boxes).reshape(-1, 4)
    small = (boxes[:, 3] - boxes[:, 1]) * scale < 64
    crowded = [
        bool(np.delete(budget.ious(b, boxes), i).max(initial=0) >= 0.3)
        for i, b in enumerate(boxes)
    ]
    return list(zip(small.tolist(), crowded, strict=True))


def frames(args, cuts):
    cfg, paths, games, skip, _ = args
    root = (
        Path(cfg["output"]).expanduser() / "detection_budget" / budget.cache_key(cfg)[0]
    )
    manifest = read_json(root / "raw.json")
    if manifest["identity"] != budget.cache_key(cfg)[1]:
        raise ValueError("Cache identity mismatch")
    for r in budget.scored_frames(paths["proposals"], skip):
        if r["game"] not in games:
            raise ValueError("Invalid game")
        file = root / f"{r['game']}_{r['frame']}.npy"
        if digest(file) != manifest["files"][file.name]:
            raise ValueError("Tensor checksum mismatch")
        raw = np.load(file, allow_pickle=False)
        w, h = r["size"]
        size = max(1, round(w * 640 / max(w, h))), max(1, round(h * 640 / max(w, h)))
        boxes = [
            {"box": b, "confidence": s}
            for label, b, s in yolox.decode(raw, (w, h), size, min(cuts), 1.0)
            if label == "player"
        ]
        # Greedy NMS retains the same high-score prefix. Check against production.
        prefix = [b for b in boxes if b["confidence"] >= config.PERSON_MIN_SCORE]
        for a, b in zip(prefix, r["detections"], strict=True):
            if not np.allclose(a["box"], b["box"], atol=1e-4, rtol=0):
                raise ValueError("Different NMS prefix")
        truth = r["truth"]
        actual = flags([t["box"] for t in truth], size[1] / h)
        features = flags([b["box"] for b in boxes], size[1] / h)
        for b, (small, crowded) in zip(boxes, features, strict=True):
            b["small"] = small
            b["crowded"] = crowded
        yield r["game"], truth, actual, boxes


def score(truth, actual, boxes):
    links = match_detections(truth, boxes)
    matched = {l["truth_index"] for l in links if l["truth_index"] is not None}
    c = Counter(frames=1, proposals=len(boxes), unmatched=len(boxes) - len(matched))
    for i, t in enumerate(truth):
        if t["role"] == "referee":
            c["referee_matches"] += int(i in matched)
        else:
            for k, include in zip(
                ("player", "small", "crowded"), (True, *actual[i]), strict=True
            ):
                if include:
                    c[k] += 1
                    c[k + "_matches"] += int(i in matched)
    return c


def metrics(c):
    tp = c["player_matches"]

    def div(n, d):
        return n / d if d else None

    return {
        "frames": c["frames"],
        "players": c["player"],
        "matched": tp,
        "proposals": c["proposals"],
        "referees": c["referee_matches"],
        "unmatched": c["unmatched"],
        "recall": div(tp, c["player"]),
        "player_precision": div(tp, c["proposals"]),
        "player_f1": div(2 * tp, c["player"] + c["proposals"]),
        "labeled_person_precision": div(tp + c["referee_matches"], c["proposals"]),
        "small_recall": div(c["small_matches"], c["small"]),
        "crowded_recall": div(c["crowded_matches"], c["crowded"]),
        "unmatched_per_frame": div(c["unmatched"], c["frames"]),
    }


def bin_key(b, cuts, mode):
    cut = next(t for t in cuts if b["confidence"] >= float(np.float32(t)))
    return (cut, *(b[k] for k in mode))


MODES = {
    "global": (),
    "size": ("small",),
    "crowd": ("crowded",),
    "both": ("small", "crowded"),
}


def labeled_candidates(data):
    for _, truth, _, boxes in data:
        for b, l in zip(boxes, match_detections(truth, boxes), strict=True):
            i = l["truth_index"]
            yield b, int(i is not None and truth[i]["role"] == "player")


def fit(data, cuts):
    """Estimate player match frequency by score bin on development only."""
    tables = {}
    pairs = list(labeled_candidates(data))
    for name, mode in MODES.items():
        bins = defaultdict(Counter)
        for b, y in pairs:
            bins[bin_key(b, cuts, mode)][y] += 1
        table = {}
        for key, c in bins.items():
            if name == "global":
                table[key] = (c[1] + 1) / (c.total() + 2)
            else:
                prior = tables["global"][key[:1]]
                table[key] = (c[1] + 20 * prior) / (c.total() + 20)
        tables[name] = table
    return tables


def calibrated(b, cuts, tables, name):
    key = bin_key(b, cuts, MODES[name])
    base = tables["global"].get(key[:1], b["confidence"])
    return tables[name].get(key, base)


def sweep(data, cuts, tables):
    by_game = defaultdict(Counter)
    for game, truth, actual, boxes in data:
        for name in ("raw", *MODES):
            scores = [
                b["confidence"] if name == "raw" else calibrated(b, cuts, tables, name)
                for b in boxes
            ]
            last = None
            for cut in cuts:
                threshold = float(np.float32(cut)) if name == "raw" else cut
                selected = tuple(i for i, s in enumerate(scores) if s >= threshold)
                if selected != last:
                    counts = score(truth, actual, [boxes[i] for i in selected])
                    last = selected
                by_game[name, cut, game].update(counts)
    return by_game


def pooled(by_game):
    totals = defaultdict(Counter)
    for (name, cut, _), c in by_game.items():
        totals[name, cut].update(c)
    return [
        dict(method=name, threshold=cut, **metrics(c))
        for (name, cut), c in totals.items()
    ]


def write_csv(file, rows):
    with file.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(by_game, key):
    games = sorted({g for _, _, g in by_game})
    sample = np.random.default_rng(731).integers(len(games), size=(2000, len(games)))

    def rates(k):
        counts = np.asarray(
            [
                [
                    by_game[(*k, g)][field]
                    for field in ("player_matches", "player", "proposals")
                ]
                for g in games
            ]
        )
        tp, n, p = counts[sample].sum(axis=1).T
        return np.array([tp / n, tp / p, 2 * tp / (n + p)])

    delta = rates(key) - rates(("raw", config.PERSON_MIN_SCORE))
    return dict(
        zip(
            ("recall", "player_precision", "player_f1"),
            np.quantile(delta, [0.025, 0.975], axis=1).T.tolist(),
            strict=True,
        )
    )


def choose(rows, target):
    baseline = next(
        r
        for r in rows
        if r["method"] == "raw" and r["threshold"] == config.PERSON_MIN_SCORE
    )
    selected = {"baseline": baseline}
    for method in ("raw", *MODES):
        group = [r for r in rows if r["method"] == method]
        selected[method + "_f1"] = max(group, key=lambda r: r["player_f1"] or 0)
        feasible = [r for r in group if r["recall"] >= target]
        if feasible:
            selected[method + "_target"] = max(
                feasible, key=lambda r: r["player_precision"]
            )
        comparable = [
            r
            for r in group
            if r["player_precision"]
            and r["player_precision"] >= baseline["player_precision"]
        ]
        if comparable:
            selected[method + "_precision_floor"] = max(
                comparable, key=lambda r: r["recall"]
            )
    return selected


def run(path):
    cfg, experiment, cohorts = plan(path)
    cuts = experiment["thresholds"]
    dest = Path(cfg["output"]).expanduser() / "confidence"
    dest.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=dest, prefix="study-"))
    print(out, flush=True)
    save(
        out / "plan.json",
        {
            "base": cfg,
            "experiment": experiment,
            "commit": git("rev-parse", "HEAD"),
            "changes": git("status", "--porcelain"),
        },
    )
    for split in SPLITS:
        args = cohorts[split]
        budget.extract_cohort(*args)
        data = list(frames(args, cuts))
        if split == "development":
            tables = fit(data, cuts)
            save(
                out / "calibration_tables.json",
                {
                    name: [[list(k), v] for k, v in table.items()]
                    for name, table in tables.items()
                },
            )
        scores = sweep(data, cuts, tables)
        rows = pooled(scores)
        write_csv(out / f"{split}.csv", rows)
        write_csv(
            out / f"{split}_games.csv",
            [
                dict(method=name, threshold=cut, game=g, **metrics(c))
                for (name, cut, g), c in scores.items()
            ],
        )
        print(split, len(data), flush=True)
    selected = choose(rows, experiment["target"])
    deltas = {
        name: bootstrap(scores, (r["method"], r["threshold"]))
        for name, r in selected.items()
    }
    pairs = list(labeled_candidates(data))
    brier = {
        name: float(
            np.mean([(calibrated(b, cuts, tables, name) - y) ** 2 for b, y in pairs])
        )
        for name in MODES
    }
    brier["raw"] = float(np.mean([(b["confidence"] - y) ** 2 for b, y in pairs]))
    save(
        out / "complete.json",
        {
            "selected": selected,
            "paired_delta95": deltas,
            "calibration_player_brier": brier,
        },
    )
    print("Calibration only. Final games excluded.")
    for name, r in selected.items():
        print(
            name,
            r["threshold"],
            round(r["recall"], 4),
            round(r["player_precision"], 4),
            round(r["player_f1"], 4),
        )
