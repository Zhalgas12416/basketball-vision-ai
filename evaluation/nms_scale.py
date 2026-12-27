"""Paired postprocessing and scale diagnostics. Never evaluate the final games."""

import csv
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np

from adapters import multiscale, yolox
from adapters import player_proposals as proposals
from configs import config
from evaluation import confidence as conf
from evaluation import detection_budget as budget
from evaluation.multigame import git, read_json, save
from evaluation.role_detector_cache import match_detections
from evaluation.role_ebard import frames_from_archive, read_frame
from evaluation.team_cache import digest


def soft(boxes, mode, value, cut):
    """Greedy Soft-NMS on native xyxy and joint confidence, shape (N,5)."""
    boxes = boxes.copy()
    output = []
    while len(boxes):
        i = boxes[:, 4].argmax()
        winner = boxes[i]
        output.append(winner.tolist())
        boxes = np.delete(boxes, i, axis=0)
        overlaps = budget.ious(winner[:4], boxes[:, :4])
        if mode == "linear":
            weights = np.where(overlaps > value, 1 - overlaps, 1)
        elif mode == "gaussian":
            weights = np.exp(-(overlaps**2) / value)
        else:
            raise ValueError("Invalid Soft-NMS mode")
        boxes[:, 4] *= weights
        boxes = boxes[boxes[:, 4] >= cut]
    return output


def inputs(args):
    cfg, paths, games, skip, _ = args
    root = (
        Path(cfg["output"]).expanduser() / "detection_budget" / budget.cache_key(cfg)[0]
    )
    if not (root / "raw.json").exists():
        budget.extract_cohort(*args)
    manifest = read_json(root / "raw.json")
    if manifest["identity"] != budget.cache_key(cfg)[1]:
        raise ValueError("Changed input")
    seen = set()
    for r in budget.scored_frames(paths["proposals"], skip):
        game = r["game"]
        file = root / f"{game}_{r['frame']}.npy"
        if game not in games or digest(file) != manifest["files"][file.name]:
            raise ValueError("Incorrect game or tensor")
        seen.add(game)
        raw = np.load(file, allow_pickle=False)
        resized = budget.validate_raw(raw, r)
        boxes = proposals.person_boxes(raw, r["size"], resized, config.PERSON_MIN_SCORE)
        yield r, boxes
    if seen != games:
        raise ValueError("Missing games")


def evaluate(r, boxes):
    truth = r["truth"]
    scale = 640 / max(r["size"])
    flags = conf.flags([t["box"] for t in truth], scale)
    predictions = [{"box": b[:4], "confidence": b[4]} for b in boxes]
    counts = conf.score(truth, flags, predictions)
    refs = np.array([t["box"] for t in truth]).reshape(-1, 4)
    for d in match_detections(truth, predictions):
        if d["truth_index"] is None:
            counts["duplicate"] += int(
                budget.ious(np.array(d["box"]), refs).max(initial=0) >= 0.5
            )
        elif truth[d["truth_index"]]["role"] == "player":
            counts["iou_sum"] += d["iou"]
    return counts


def summarize(c):
    return dict(
        **conf.metrics(c),
        small=c["small"],
        small_hits=c["small_matches"],
        crowded=c["crowded"],
        crowded_hits=c["crowded_matches"],
        duplicates=c["duplicate"],
        mean_iou=c["iou_sum"] / c["player_matches"] if c["player_matches"] else None,
        ms=c["elapsed"] * 1000 / c["frames"],
    )


def aggregate(scores):
    totals = defaultdict(Counter)
    for (name, game), counts in scores.items():
        totals[name].update(counts)
    return {name: summarize(c) for name, c in totals.items()}


def suppression(args, exp):
    scores = defaultdict(Counter)
    for r, boxes in inputs(args):
        for mode in ("hard", "linear", "gaussian"):
            for value in exp[mode]:
                t = perf_counter()
                if mode == "hard":
                    kept = proposals.suppress(boxes, value)
                else:
                    kept = soft(boxes, mode, value, config.PERSON_MIN_SCORE)
                elapsed = perf_counter() - t
                if mode == "hard" and value == config.NMS_IOU:
                    for a, b in zip(kept, r["detections"], strict=True):
                        if not np.allclose(a[:4], b["box"], rtol=0, atol=1e-4):
                            raise ValueError("NMS baseline differs")
                c = evaluate(r, kept)
                c["elapsed"] = elapsed
                scores[f"{mode}_{value}", r["game"]].update(c)
    return scores


def save_scores(out, name, scores):
    conf.write_csv(
        out / (name + "_games.csv"),
        [dict(method=m, game=g, **summarize(c)) for (m, g), c in scores.items()],
    )
    result = aggregate(scores)
    conf.write_csv(
        out / (name + ".csv"), [dict(method=m, **r) for m, r in result.items()]
    )
    return result


def start(path):
    exp = read_json(path)
    if (
        set(exp)
        != {
            "base",
            "hard",
            "linear",
            "gaussian",
            "extra_score",
            "sample_per_game",
            "seed",
        }
        or not all(config.PERSON_MIN_SCORE < t <= 1 for t in exp["extra_score"])
        or config.NMS_IOU not in exp["hard"]
        or not all(
            0 < v <= 1 for mode in ("hard", "linear", "gaussian") for v in exp[mode]
        )
        or not 1 <= exp["sample_per_game"] <= 28
    ):
        raise ValueError("Invalid NMS or scale plan")
    cfg, _, cohorts = conf.plan(path.parent / exp["base"])
    dest = Path(cfg["output"]).expanduser() / "nms_scale"
    dest.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=dest, prefix="study-"))
    print(out, flush=True)
    cv2.setNumThreads(4)
    save(
        out / "plan.json",
        {
            "experiment": exp,
            "base": cfg,
            "revision": git("rev-parse", "HEAD"),
            "confidence": read_json(path.parent / exp["base"]),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "changes": git("status", "--porcelain"),
        },
    )
    for name, args in cohorts.items():
        scores = suppression(args, exp)
        result = save_scores(out, "nms_" + name, scores)
        print(
            name,
            [
                (k, round(v["recall"], 4), round(v["player_precision"], 4))
                for k, v in result.items()
            ],
            flush=True,
        )
    return out, exp, cohorts


def sample(args, exp):
    _, paths, games, skip, _ = args
    groups = defaultdict(list)
    for r in budget.scored_frames(paths["proposals"], skip):
        groups[r["game"]].append(r)
    if set(groups) != games:
        raise ValueError("Incorrect sample split")
    rng = np.random.default_rng(exp["seed"])
    for g in sorted(groups):
        rows = groups[g]
        for i in sorted(
            rng.choice(len(rows), size=exp["sample_per_game"], replace=False)
        ):
            yield rows[i]


def merge(full, extra):
    return proposals.suppress(np.asarray(full + extra))


def views(net, image):
    rgb = np.asarray(image)
    w, h = image.size
    start = perf_counter()
    hits = yolox._infer(net, image, config.PERSON_MIN_SCORE, config.BALL_MIN_CONFIDENCE)
    full = [[*b, s] for label, b, s in hits if label == "player"]
    base = perf_counter() - start
    yield "full", full, base
    for count, mode in [(2, "halves"), (3, "tiles")]:
        start = perf_counter()
        extra = [
            p
            for region in multiscale._regions(w, h, count)
            for p in multiscale._view(net, rgb, region)
            if p[4] >= config.PERSON_MIN_SCORE
        ]
        elapsed = base + perf_counter() - start
        for variant in [mode, mode + "_small"] + (["supported"] if count == 3 else []):
            t = perf_counter()
            if variant.endswith("_small"):
                additions = [p for p in extra if (p[3] - p[1]) * 640 / max(w, h) < 64]
            elif variant == "supported":
                additions = [
                    p
                    for p in extra
                    if p[4] >= multiscale.MIN_UNSUPPORTED_SCORE
                    or any(
                        multiscale.iou(p, q) >= multiscale.MIN_TILE_IOU for q in full
                    )
                ]
            else:
                additions = extra
            combined = merge(full, additions)
            yield variant, combined, elapsed + (perf_counter() - t)


def scale(out, exp, cohorts):
    cv2.setNumThreads(4)
    net = yolox._network()
    for name, args in cohorts.items():
        _, paths, games, _, excluded = args
        records = list(sample(args, exp))
        save(out / f"{name}_sample.json", [(r["game"], r["frame"]) for r in records])
        scores = defaultdict(Counter)
        with ZipFile(paths["detection"]) as archive:
            files = frames_from_archive(archive, games, excluded)
            for i, r in enumerate(records):
                g, f = r["game"], r["frame"]
                file = out / f"{g}_{f}.json"
                if file.exists():
                    predictions = read_json(file)
                else:
                    image, truth = read_frame(archive, files[g, f], Counter())
                    if truth != [(t["role"], tuple(t["box"])) for t in r["truth"]]:
                        raise ValueError("Frame mismatch")
                    predictions = list(views(net, image))
                    save(file, predictions)
                for mode, boxes, elapsed in predictions:
                    if mode == "full":
                        for a, b in zip(boxes, r["detections"], strict=True):
                            if not np.allclose(a[:4], b["box"], rtol=0, atol=1e-4):
                                raise ValueError("Fresh detector mismatch")
                    counts = evaluate(r, boxes)
                    counts["elapsed"] = elapsed
                    scores[mode, g].update(counts)
                if i % 8 == 7:
                    print(name, i + 1, flush=True)
        result = save_scores(out, "scale_" + name, scores)
        print(
            name,
            [
                (
                    k,
                    round(v["recall"], 4),
                    round(v["player_precision"], 4),
                    v["small_hits"],
                    v["small"],
                )
                for k, v in result.items()
            ],
            flush=True,
        )


def confirm_halves(out, args, exp):
    """Reuse verified full detections. Two additional forward passes per remaining frame."""
    _, paths, games, skip, excluded = args
    pilot = {(r["game"], r["frame"]) for r in sample(args, exp)}
    scores = defaultdict(Counter)
    net = yolox._network()
    cv2.setNumThreads(4)
    with ZipFile(paths["detection"]) as archive:
        files = frames_from_archive(archive, games, excluded)
        records = list(budget.scored_frames(paths["proposals"], skip))
        records.sort(key=lambda r: (r["game"], r["frame"]) in pilot)
        for j, r in enumerate(records):
            g, f = r["game"], r["frame"]
            full = [[*d["box"], d["confidence"]] for d in r["detections"]]
            file = out / f"{g}_{f}.json"
            if (g, f) in pilot and file.exists():
                predictions = {k: (boxes, t) for k, boxes, t in read_json(file)}
                boxes, elapsed = predictions["halves"]
                elapsed -= predictions["full"][1]
            else:
                image, truth = read_frame(archive, files[g, f], Counter())
                if truth != [(t["role"], tuple(t["box"])) for t in r["truth"]]:
                    raise ValueError("Frame mismatch")
                start = perf_counter()
                boxes = multiscale.proposals(
                    net, np.asarray(image), modes=("halves",), full_boxes=full
                )["halves"]
                boxes = [p for p in boxes if p[4] >= config.PERSON_MIN_SCORE]
                elapsed = perf_counter() - start
                save(out / f"extra_{g}_{f}.json", boxes)
            for method, b in [("full", full), ("halves", boxes)]:
                c = evaluate(r, b)
                if method == "halves":
                    c["elapsed"] = elapsed
                scores[method, g].update(c)
            if j % 50 == 49:
                print(j + 1, flush=True)
    return save_scores(out, "halves_calibration", scores)


def intervals(file, baseline, seed):
    """Paired 95% percentile intervals over games for pooled rate differences."""
    with file.open(encoding="utf8") as f:
        rows = defaultdict(dict)
        for row in csv.DictReader(f):
            rows[row["method"]][row["game"]] = row
    games = sorted(rows[baseline])
    sample = np.random.default_rng(seed).integers(len(games), size=(2000, len(games)))

    def rates(method):
        if set(rows[method]) != set(games):
            raise ValueError("Unpaired games")
        keys = [
            "matched",
            "players",
            "proposals",
            "small_hits",
            "small",
            "crowded_hits",
            "crowded",
        ]
        values = np.array([[int(rows[method][g][k]) for k in keys] for g in games])
        tp, n, p, s, m, c, k = values[sample].sum(axis=1).T
        with np.errstate(invalid="ignore", divide="ignore"):
            return {
                "recall": tp / n,
                "precision": tp / p,
                "small": s / m,
                "crowded": c / k,
            }

    base = rates(baseline)
    result = {}
    for name in rows:
        result[name] = {}
        for key, value in rates(name).items():
            delta = value - base[key]
            valid = delta[np.isfinite(delta)]
            result[name][key] = (
                np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None
            )
    return result


def retained(full, merged, cut):
    """Reinsert full-frame boxes after filtering the surviving crop additions."""
    original = {tuple(p) for p in full}
    return merge(full, [p for p in merged if p[4] >= cut and tuple(p) not in original])


def extra_scores(out, args, exp):
    _, paths, _, skip, _ = args
    scores = defaultdict(Counter)
    for r in budget.scored_frames(paths["proposals"], skip):
        g, f = r["game"], r["frame"]
        full = [[*d["box"], d["confidence"]] for d in r["detections"]]
        direct = out / f"extra_{g}_{f}.json"
        if direct.exists():
            boxes = read_json(direct)
        else:
            views_by_name = {m: b for m, b, _ in read_json(out / f"{g}_{f}.json")}
            boxes = views_by_name["halves"]
        scores["full", g].update(evaluate(r, full))
        for cut in exp["extra_score"]:
            start = perf_counter()
            selected = retained(full, boxes, cut)
            elapsed = perf_counter() - start
            counts = evaluate(r, selected)
            counts["elapsed"] = elapsed
            scores[f"extra_{cut}", g].update(counts)
    return save_scores(out, "extra_calibration", scores)


def finish(out, exp):
    summary = {}
    for name, baseline in [
        ("nms_calibration", "hard_0.5"),
        ("scale_calibration", "full"),
        ("halves_calibration", "full"),
        ("extra_calibration", "full"),
    ]:
        summary[name] = intervals(out / f"{name}_games.csv", baseline, exp["seed"])
    save(out / "complete.json", {"paired_delta95": summary, "final_evaluated": False})


def run(path):
    out, exp, cohorts = start(path)
    scale(out, exp, cohorts)
    confirm_halves(out, cohorts["calibration"], exp)
    extra_scores(out, cohorts["calibration"], exp)
    finish(out, exp)
    print("NMS and scale study complete", out)
