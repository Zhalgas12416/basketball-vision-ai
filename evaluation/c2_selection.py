"""C.2A: CPU-only replay of the frozen full + two-strip candidate pool."""
import csv
import hashlib
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from adapters.active_player import cues
from adapters.base_tracker import Observation
from adapters.player_cues import MotionSupport
from evaluation import confidence as conf, detection_budget as budget, nms_scale as scale
from evaluation.multigame import git, read_json, save
from evaluation.role_detector_cache import MATCH_IOU, match_detections
from evaluation.role_ebard import frames_from_archive, read_frame
from evaluation.team_cache import digest
from identification.role_classifier import GEOMETRY_DIM, role_features, score_role


def require(ok, message):
    if not ok:
        raise ValueError(message)


def snapshot(folder):
    h = hashlib.sha256()
    for f in sorted(folder.iterdir()):
        if f.suffix in (".json", ".csv", ".txt"):
            h.update(f.name.encode() + bytes.fromhex(digest(f)))
    return h.hexdigest()


def reviewed(folder):
    queue = read_json(folder / "key.json")
    a, b = ["".join((folder / f"{s}.txt").read_text().split()) for s in ("primary", "second")]
    edits = read_json(folder / "overrides.json")
    labels = {}
    for i, (row, u, v) in enumerate(zip(queue, a, b, strict=True)):
        if row["source"] == "extra":
            code = edits.get(str(i), u if u == v else "U")
            key = row["game"], row["frame"], tuple(row["box"])
            labels[key] = "D" if row["iou"] >= .5 else code
    require(Counter(labels.values()) == Counter(S=160, B=23, U=49, D=3, P=1, L=2, F=2),
            "Unexpected Phase 1 review")
    return labels


def check_boxes(boxes, size):
    w, h = size
    for x, y, r, b, score in boxes:
        require(0 <= x < r <= w and 0 <= y < b <= h and .5 <= score <= 1,
                "Invalid native xyxy candidate or confidence")


def records(args, split, folder, exp, cuts, tables):
    cfg, paths, _, skip, _ = args
    root = Path(cfg["output"]) / "detection_budget" / budget.cache_key(cfg)[0]
    pilot = [(r["game"], r["frame"]) for r in scale.sample(args, exp)]
    require(pilot == list(map(tuple, read_json(folder / f"{split}_sample.json"))),
            "Pilot frame mismatch")
    name = "scale_development" if split == "development" else "halves_calibration"
    with (folder / f"{name}_games.csv").open() as f:
        expected = {r["game"]: r for r in csv.DictReader(f) if r["method"] == "halves"}
    counts = defaultdict(Counter)
    result = {}
    # conf.frames verifies the raw tensor hashes and cache identity. No extraction path.
    for r, (g, truth, _, low) in zip(budget.scored_frames(paths["proposals"], skip),
                                    conf.frames(args, cuts), strict=True):
        key = g, r["frame"]
        if split == "development" and key not in pilot:
            continue
        require(g == r["game"] and truth == r["truth"] and key not in result, "Frame mismatch")
        raw = np.load(root / f"{g}_{key[1]}.npy", allow_pickle=False)
        budget.validate_raw(raw, r)
        full = [[*d["box"], d["confidence"]] for d in r["detections"]]
        if key in pilot:
            views = {m: v for m, v, _ in read_json(folder / f"{g}_{key[1]}.json")}
            require(np.allclose(views["full"], full, atol=1e-6, rtol=0), "Full view differs")
            pool = views["halves"]
        else:
            pool = read_json(folder / f"extra_{g}_{key[1]}.json")
        check_boxes(pool, r["size"])
        counts[g].update(scale.evaluate(r, pool))
        calibrated = [[*d["box"], d["confidence"]] for d in low
                      if conf.calibrated(d, cuts, tables, "both") >= .15]
        result[key] = r, pool, full, calibrated
    require(set(counts) == set(expected) == args[2], "Unpaired games")
    for g, c in counts.items():
        for k, value in scale.summarize(c).items():
            if k != "ms" and value is not None:
                require(np.isclose(value, float(expected[g][k]), rtol=0, atol=1e-10),
                        f"Archived crop mismatch {g} {k}")
    return result


def scores(model, features, confidence):
    # Keep the fitted intercept. Mean imputation zeros the excluded logit terms.
    require(model["variant"] == "combined", "Expected frozen combined model")
    mean = np.asarray(model["mean"])
    geom, role = features.copy(), features.copy()
    geom[:, GEOMETRY_DIM:] = mean[GEOMETRY_DIM:]
    role[:, :GEOMETRY_DIM] = mean[:GEOMETRY_DIM]
    return dict(confidence=np.asarray(confidence), geometry=score_role(model, geom),
                role=score_role(model, role), combined=score_role(model, features))


def features(image, key, pool, model):
    people = [Observation(*key, 0., "player", p[:4], "yolox", confidence=p[4],
                          temp_track_id=str(i)) for i, p in enumerate(pool)]
    signals = cues(image, image.size, people, 0., MotionSupport())
    rgb = np.asarray(image)
    matrix = np.array([role_features(rgb, p[:4], s) for p, s in zip(pool, signals, strict=True)])
    return scores(model, matrix.reshape(len(pool), -1 if pool else len(model["mean"])),
                  [p[4] for p in pool])


def matched(truth, boxes):
    links = match_detections(truth, [{"box": p[:4], "confidence": p[4]} for p in boxes])
    return {d["truth_index"]: i for i, d in enumerate(links)
            if d["truth_index"] is not None and truth[d["truth_index"]]["role"] == "player"}


def choose(rows, floor):
    candidates = [r for r in rows if r["method"].startswith("combined_")
                  and (r["player_precision"] or 0) >= floor]
    return max(candidates, key=lambda r: (r["recall"], r["player_precision"]))["method"] if candidates else None


def inputs(plan):
    folders = {k: Path(plan[k]) for k in ("scale", "confidence", "review")}
    for k, folder in folders.items():
        require(snapshot(folder) == plan["pins"][k], f"Changed {k} snapshot")
    exp = read_json(Path("configs/nms_scale.json"))
    cfg, study, cohorts = conf.plan(Path("configs") / exp["base"])
    for k in ("scale", "confidence"):
        old = read_json(folders[k] / "plan.json")
        done = read_json(folders[k] / "complete.json")
        require(old["base"] == cfg and (done["final_evaluated"] is False if k == "scale" else "selected" in done),
                "Changed base or split")
        if k == "scale":
            # extra_score was introduced after the pilot cache was built.
            expected = {a: v for a, v in exp.items() if a != "extra_score"}
            expected["views"] = ["halves", "tiles", "supported"]
        else:
            expected = study
        require(old["experiment"] == expected, "Changed study")
    policy = Path(cfg["root"]).expanduser() / cfg["policy"]
    require(MATCH_IOU == .5 and digest(policy) == cfg["sha256"]["policy"], "Policy or IoU mismatch")
    table = read_json(folders["confidence"] / "calibration_tables.json")
    tables = {k: {tuple(x): y for x, y in v} for k, v in table.items()}
    return cohorts, folders["scale"], exp, study["thresholds"], tables, read_json(policy)["role_model"]


def summary(c):
    row = scale.summarize(c)
    del row["ms"]  # No detector inference in this diagnostic.
    pool = c["pool_frames"] > 0
    return dict(**row, retained=c["retained"] if pool else None,
                original_tp=c["original_tp"] if pool else None,
                **{f"kept_{k}": c[k] if c["review_frames"] else None for k in "SBUDPLF"})


def write_results(out, split, counts, seed):
    totals = defaultdict(Counter)
    games = []
    for (method, game), c in counts.items():
        games.append(dict(method=method, game=game, **summary(c)))
        totals[method].update(c)
    rows = [dict(method=m, **summary(c)) for m, c in totals.items()]
    csv_path = out / f"{split}_games.csv"
    conf.write_csv(csv_path, games)
    conf.write_csv(out / f"{split}.csv", rows)
    save(out / f"{split}_delta95.json", scale.intervals(csv_path, "calibrated", seed))
    return rows


def examples(out, archive, files, cases, seed):
    rng = np.random.default_rng(seed)
    tiles = []
    for kind, items in cases.items():
        for i in rng.choice(len(items), min(3, len(items)), replace=False):
            key, box, score = items[i]
            image, _ = read_frame(archive, files[key], Counter())
            l, t, r, b = box
            side = min(*image.size, max(230, round(2.4 * max(r-l, b-t))))
            x = max(0, min(image.width-side, round((l+r-side)/2)))
            y = max(0, min(image.height-side, round((t+b-side)/2)))
            tile = image.crop((x,y,x+side,y+side)).resize((320,320))
            draw = ImageDraw.Draw(tile)
            draw.rectangle([(l-x)*320/side, (t-y)*320/side, (r-x)*320/side, (b-y)*320/side],
                           outline="yellow", width=2)
            draw.rectangle((0,0,320,34), fill="black")
            draw.text((6,2), f"{kind}  {score}\n{key[0]}  frame {key[1]}", fill="white")
            tiles.append(tile)
    if tiles:
        page = Image.new("RGB", (960,320*((len(tiles)+2)//3)))
        for i, tile in enumerate(tiles):
            page.paste(tile, (i%3*320, i//3*320))
        page.save(out / "examples.jpg", quality=94)


def replay(args, data, model, plan, labels, selected, out):
    _, paths, games, _, excluded = args
    counts, cases = defaultdict(Counter), defaultdict(list)
    seen = set()
    cost = Counter()
    with ZipFile(paths["detection"]) as archive:
        files = frames_from_archive(archive, games, excluded)
        for key, (r, pool, full, calibrated) in data.items():
            image, refs = read_frame(archive, files[key], Counter())
            truth = r["truth"]
            require(image.size == tuple(r["size"]) and
                    refs == [(t["role"], tuple(t["box"])) for t in truth], "Native frame mismatch")
            start = perf_counter()
            values = features(image, key, pool, model)
            cost.update(seconds=perf_counter()-start, candidates=len(pool), frames=1)
            original = matched(truth, pool)
            audit = {}
            for i, p in enumerate(pool):
                uid = (*key, tuple(p[:4]))
                if uid in labels:
                    require(uid not in seen and i not in original.values(), "Review collision")
                    seen.add(uid)
                    audit[i] = labels[uid]
            for name, boxes in (("full", full), ("calibrated", calibrated)):
                counts[name, key[0]].update(scale.evaluate(r, boxes))
            cache = {}
            for variant, scores_for_frame in values.items():
                for cut in plan["cuts"]:
                    method = f"{variant}_{cut}"
                    indices = tuple(np.flatnonzero(scores_for_frame >= cut))
                    if indices not in cache:
                        boxes = [pool[i] for i in indices]
                        c = scale.evaluate(r, boxes)
                        c.update(pool_frames=1, review_frames=int(bool(labels)),
                                 retained=sum(i in indices for i in original.values()),
                                 original_tp=len(original))
                        c.update(code for i, code in audit.items() if i in indices)
                        cache[indices] = c
                    counts[method, key[0]].update(cache[indices])
                    if method == selected and labels:
                        hits = matched(truth, [pool[i] for i in indices])
                        base = matched(truth, calibrated)
                        for j in sorted(base.keys() - hits.keys()):
                            cases["Lost vs calibrated (reference)"].append((key, truth[j]["box"], ""))
                        for j in sorted(hits.keys() - base.keys()):
                            cases["Recovered vs calibrated"].append((key, pool[indices[hits[j]]][:4], ""))
                        for j, i in original.items():
                            if i not in indices and j not in hits:
                                cases["Rejected player"].append((key, pool[i][:4], f"{scores_for_frame[i]:.3f}"))
                        for i, code in audit.items():
                            if code in "SB" and i in indices:
                                cases["Retained spectator/bench"].append((key, pool[i][:4], f"{scores_for_frame[i]:.3f}"))
            if cost["frames"] % 100 == 0:
                print(cost["frames"], flush=True)
        require(seen == set(labels), "Missing reviewed boxes")
        examples(out, archive, files, cases, plan["seed"])
    return counts, dict(cost)


def run(path):
    start = perf_counter()
    cv2.setNumThreads(4)
    plan = read_json(path)
    cohorts, folder, exp, cuts, tables, model = inputs(plan)
    out = Path(tempfile.mkdtemp(dir=folder.parents[1], prefix="c2a-"))
    print(out, flush=True)
    labels = reviewed(Path(plan["review"]))
    selected = None
    timing = {}
    for split in ("development", "calibration"):
        args = cohorts[split]
        data = records(args, split, folder, exp, cuts, tables)
        print(split, len(data), flush=True)
        counts, timing[split] = replay(args, data, model, plan, labels if split == "calibration" else {},
                                       selected, out)
        rows = write_results(out, split, counts, plan["seed"])
        if split == "development":
            selected = choose(rows, plan["floor"])
            if selected is None:
                selected = max((r for r in rows if r["method"].startswith("combined_")),
                               key=lambda r: r["player_f1"])["method"]
                print("No precision-eligible point. F1 fallback for diagnostics only.")
            print("Development lock", selected, flush=True)
        else:
            metrics = {r["method"]: r for r in rows}
            require([metrics[k]["matched"] for k in ("full","calibrated","confidence_0.5")]
                    == [2826,3009,3341], "C.2 regression")
            check = metrics["confidence_0.5"]
            require((check["players"], check["proposals"], check["referees"],
                     check["kept_S"], check["kept_B"]) == (3881, 10364, 789, 160, 23),
                    "Pool or review regression")
    save(out / "complete.json", dict(plan=plan, selected=selected, cost=timing,
                                    seconds=perf_counter()-start, revision=git("rev-parse","HEAD"),
                                    source=digest(Path(__file__)), final_evaluated=False))
    print("Completed", out)
