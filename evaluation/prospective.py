"""C.2I prospective CPU validation. See docs/prospective.md."""

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter
from datetime import date
from pathlib import Path
from time import perf_counter

import numpy as np

from evaluation import confidence, detection_budget
from evaluation.role_detector_cache import MATCH_IOU, match_detections
from evaluation.team_cache import digest

STUDIO_PIN = "99ff1fd94ad28083be67ac8998ad33da185d62f8f44bac1efdf02017dfee4320"
GAMES_PIN = "9adb361b5b44e36bceb64709396b6842b86c924f7be84b002fe8cc110eb38ea6"
LOCK = "21566e4008ceab2b1c70b2363f6de42f5873d326d99dee1b3b1e0a65e042172c"


def require(ok, error):
    if not ok:
        raise ValueError(error)


def unique(pairs):
    require(len(dict(pairs)) == len(pairs), "Duplicate JSON key")
    return dict(pairs)


def read(path, sha=None):
    data = path.read_bytes()
    if sha is not None:
        require(
            hashlib.sha256(data).hexdigest() == sha, "Digest mismatch: " + path.name
        )
    return json.loads(data, object_pairs_hook=unique)


def write(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def lock(obj):
    require(
        hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest() == LOCK,
        "Protocol differs from fbcc457",
    )
    return obj


PROTOCOL = lock(
    read(Path(__file__).with_name("c2_dot_dec27") / "validation_protocol.json")
)
P, B, D = (PROTOCOL[k] for k in ("player", "ball", "data"))
require(P["match_iou"] == MATCH_IOU, "Matcher drift")


def known(value):
    require(
        isinstance(value, str)
        and value.strip().casefold()
        not in (
            "",
            "?",
            "na",
            "n/a",
            "unknown",
            "pending",
            "unresolved",
            "none",
            "tbd",
        ),
        "Unresolved provenance",
    )
    return value.strip().casefold()


def independent(history, games):
    require(history and games, "Empty history or cohort")
    seen = set()
    for i, g in enumerate(history + games):
        keys = {
            (k, known(g.get(k)))
            for k in ("game_id", "recording_id", "origin", "sha256")
        }
        require(re.fullmatch("[0-9a-f]{64}", g["sha256"]), "Invalid source hash")
        day, a, b = known(g.get("fixture")).split("|")
        require(known(a) != known(b), "Invalid teams")
        keys.add(("fixture", date.fromisoformat(day), *sorted((known(a), known(b)))))
        if i >= len(history):
            require(
                not keys & seen, "Repeated game, recording, fixture, origin or bytes"
            )
        seen.update(keys)


def blind(meta):
    known(meta.get("annotator"))
    require(
        not any(k in meta for k in ("predictions", "auto_labels", "pseudo_labels")),
        "Prediction provenance",
    )
    require(
        meta.get("method") == "manual"
        and meta.get("blind") is True
        and meta.get("model_assisted") is False,
        "Independent manual labels required",
    )


def number(v):
    return type(v) in (int, float) and math.isfinite(v)


def validate_ball(label):
    require(isinstance(label, dict), "Missing ball label")
    state = label.get("state")
    u, v = label.get("u"), label.get("v")
    if state in ("visible", "partial"):
        require(
            number(u) and number(v) and 0 <= u < 1920 and 0 <= v < 1080, "Bad centre"
        )
    else:
        require(
            state in ("absent", "occluded", "unresolved") and u is None and v is None,
            "Skip, missing state or invalid coordinates",
        )


def validate_roles(truth):
    require(isinstance(truth, list), "Missing role labels")
    seen = set()
    for r in truth:
        require(
            not any(k in r for k in ("prediction", "confidence", "model", "auto")),
            "Predicted role",
        )
        require(
            r["role"] in ("player", "referee", "bench", "spectator", "ambiguous"),
            "Bad role",
        )
        x, y, a, b = r["box"]
        require(
            all(map(number, r["box"]))
            and 0 <= x < a <= 1920
            and 0 <= y < b <= 1080
            and tuple(r["box"]) not in seen,
            "Invalid or duplicate role box",
        )
        seen.add(tuple(r["box"]))
        if r["role"] == "player":
            require(
                all(type(r.get(k)) is bool for k in ("boundary", "inbound")),
                "Missing flags",
            )


def player_policy(pool, combined, calibrated, role):
    base = [
        b for b, s in zip(pool, combined, strict=True) if s >= P["baseline_combined"]
    ]
    union = base.copy()
    for b, s in sorted(calibrated, key=lambda pair: -pair[0][4]):
        if s < P["calibrated_full_floor"]:
            continue
        if (
            not union
            or detection_budget.ious(
                np.array(b[:4]), np.array([q[:4] for q in union])
            ).max()
            < P["rescue_duplicate_iou"]
        ):
            union.append(b)
    if len(union) == len(base):
        return base, base.copy()
    values = role(union)
    require(len(values) == len(union), "Incomplete union scores")
    return base, base + [
        b
        for b, s in zip(union[len(base) :], values[len(base) :], strict=True)
        if s >= P["extra_role_cut"]
    ]


def route(native, fallback):
    if native is not None and native[2] >= B["native_tile_cut"]:
        return native, native
    extra = fallback()
    return None, extra if extra is not None and extra[2] >= B["ebard_cut"] else None


def people(truth, boxes):
    refs = [r for r in truth if r["role"] in ("player", "referee")]
    aux = [r for r in truth if r["role"] not in ("player", "referee")]
    flags = confidence.flags([r["box"] for r in refs], 640 / 1920)
    c = Counter(
        frames=1,
        predictions=len(boxes),
        ambiguous_refs=sum(r["role"] == "ambiguous" for r in aux),
    )
    hit, unused = set(), []
    for d in match_detections(refs, [{"box": b[:4]} for b in boxes]):
        j = d["truth_index"]
        if j is None:
            unused.append({"box": d["box"]})
        elif refs[j]["role"] == "referee":
            c["official_fp"] += 1
        else:
            hit.add(j)
            c["iou_sum"] += d["iou"]
    for d in match_detections(aux, unused):
        j = d["truth_index"]
        c["unmatched" if j is None else aux[j]["role"] + "_overlap"] += 1
    for j, r in enumerate(refs):
        if r["role"] == "player":
            c["players"] += 1
            for k, v in zip(
                ("small", "crowded", "boundary", "inbound"),
                (*flags[j], r["boundary"], r["inbound"]),
                strict=True,
            ):
                if v:
                    c[k] += 1
                    c[k + "_hits"] += int(j in hit)
    c.update(tp=len(hit), fp=len(boxes) - len(hit), fn=c["players"] - len(hit))
    return c, hit


def balls(label, pred):
    state = label["state"]
    c = Counter({state: 1, state + "_outputs": int(pred is not None)})
    if state in ("occluded", "unresolved"):
        return c
    if state == "absent":
        c.update(absent_fp=int(pred is not None), fp=int(pred is not None))
        return c
    dist = math.inf if pred is None else math.dist(pred[:2], (label["u"], label["v"]))
    c["positives"] += 1
    for radius in (8, 16, 32):
        c["hit" + str(radius)] += int(dist <= radius)
    ok = dist <= B["center_tolerance_px"]
    wrong = pred is not None and not ok
    c.update(
        tp=int(ok),
        fp=int(wrong),
        fn=int(not ok),
        wrong=int(wrong),
        missing=int(pred is None),
    )
    c[state + "_hits"] += int(ok)
    return c


def checked_path(root, value):
    path = (root / value).resolve()
    require(path.is_file(), "Missing local input " + path.name)
    return path


def protocol_id(cfg):
    if cfg["version"] == 2:
        from evaluation.time_forward import binding

        return binding(cfg)
    return LOCK


def cache_dir(root, cfg, pin):
    return root / (("cache-v2-" if cfg["version"] == 2 else "cache-") + pin)


def registry(root, cfg):
    temporal = cfg.get("version") == 2
    if temporal:
        from evaluation.time_forward import check_registry

        history = check_registry(root, cfg)
    else:
        require("freeze" not in cfg, "Temporal manifest requires v2")
        require(cfg["history_complete"] is True, "Unverified inspection history")
        known(cfg["history_reviewed_by"])
        path = checked_path(root, cfg["history"])
        history = read(path, cfg["history_sha256"])
    # The studio manifest has four known recordings, including the old holdout.
    old = read(
        checked_path(root, cfg["old_ball_manifest"]),
        STUDIO_PIN,
    )["split_plan"]
    require(
        set(old["development"] + old["test"]) <= {g["sha256"] for g in history},
        "History missing inspected Studio source",
    )
    prior = read(
        checked_path(root, cfg["old_role_manifest"]),
        read(Path("configs/multigame.json"))["sha256"]["manifest"],
    )
    exposed = {
        name.rsplit("-", 1)[-1] for names in prior["games"].values() for name in names
    }
    ids = checked_path(root, cfg["old_game_ids"]).read_text().strip().splitlines()
    require(
        hashlib.sha256("\n".join(ids).encode()).hexdigest() == GAMES_PIN,
        "Wrong prior IDs",
    )
    for game in cfg["games"]:
        require(
            game["independence_verified"] is True and game["full_game"] is True,
            "Unconfirmed game provenance",
        )
        known(game["independence_evidence"])
        require(
            not any(
                i.casefold() in (game["recording_id"] + " " + game["origin"]).casefold()
                for i in ids
            ),
            "Exposed recording",
        )
        require(
            not exposed.intersection(re.findall(r"[0-9]+", game["game_id"])),
            "Exposed E-BARD game",
        )
    if not temporal:
        independent(history, cfg["games"])


def video(path):
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        tb = [stream.time_base.numerator, stream.time_base.denominator]
        last = None
        for i, f in enumerate(container.decode(stream)):
            require(
                (f.width, f.height) == (1920, 1080)
                and f.pts is not None
                and (last is None or f.pts > last)
                and f.time_base == stream.time_base,
                "Expected native 1920x1080 video with increasing source PTS",
            )
            last = f.pts
            yield i, f.pts, tb, f


def sample(path, g, seed):
    require(digest(path) == g["sha256"], "Full game SHA256 mismatch")
    times = [(pts, tb) for _, pts, tb, _ in video(path)]
    n, m = g["ball_frames"], g["player_frames"]
    low, high = D["player_frames_per_game"]
    require(
        type(n) is int and type(m) is int and low <= m <= high and m <= n <= len(times),
        "Invalid sample counts",
    )
    rng = random.Random(str(seed) + ":" + g["sha256"])
    order = rng.sample(range(len(times)), n)
    roles = set(order[:m])
    return {
        "game_id": g["game_id"],
        "sha256": g["sha256"],
        "frame_count": len(times),
        "width": 1920,
        "height": 1080,
        "time_base": times[0][1],
        "frames": [
            {"frame": i, "source_pts": times[i][0], "players": i in roles}
            for i in sorted(order)
        ],
    }


def validate_labels(g, sample, data):
    blind(data)
    require(
        data["sha256"] == g["sha256"]
        and data["game_id"] == g["game_id"]
        and data["time_base"] == sample["time_base"]
        and data["selection_sha256"] == g["selection_sha256"]
        and (data["width"], data["height"]) == (1920, 1080),
        "Label/source mismatch",
    )
    counts = Counter()
    require(data.get("mode", "blind") == "blind", "Unblinded labels")
    require(len(data["labels"]) == len(sample["frames"]), "Missing or extra labels")
    for frame, row in zip(sample["frames"], data["labels"], strict=True):
        require(
            type(row["source_pts"]) is int
            and row["source_pts"] == frame["source_pts"]
            and type(row["frame"]) is int
            and row["frame"] == frame["frame"],
            "Wrong frame or PTS",
        )
        require(
            not any(k in row for k in ("prediction", "confidence", "model", "auto")),
            "Unexpected prediction fields",
        )
        validate_ball(row)
        counts[row["state"]] += 1
        if frame["players"]:
            require(row.get("exhaustive") is True, "Incomplete player annotations")
            validate_roles(row.get("truth"))
            counts["players"] += sum(r["role"] == "player" for r in row["truth"])
        else:
            require("truth" not in row, "Unscheduled player labels")
    require(
        counts["players"] and counts["visible"] + counts["partial"],
        "Missing game observations",
    )
    return counts


def prepare(path, planning=False):
    root = path.parent
    cfg = read(path)
    require(
        cfg["version"] in (1, 2)
        and type(cfg["seed"]) is int
        and len(cfg["games"]) >= D["new_games_min"],
        "Need at least three independent games",
    )
    registry(root, cfg)
    paths = [checked_path(root, g["video"]) for g in cfg["games"]]
    selection = {
        "seed": cfg["seed"],
        "protocol": protocol_id(cfg),
        "games": [
            sample(file, g, cfg["seed"])
            for file, g in zip(paths, cfg["games"], strict=True)
        ],
    }
    dest = root / cfg["selection"]
    if planning:
        require(
            dest.resolve().is_relative_to(Path("runs").resolve()),
            "Use ignored runs/ directory",
        )
        write(dest, selection)
        print("Selection SHA256", digest(dest))
        return
    require(read(dest, cfg["selection_sha256"]) == selection, "Sample mismatch")
    labels, totals = [], Counter()
    for g, s in zip(cfg["games"], selection["games"], strict=True):
        data = read(checked_path(root, g["labels"]), g["labels_sha256"])
        totals.update(
            validate_labels(dict(g, selection_sha256=cfg["selection_sha256"]), s, data)
        )
        labels.append(data["labels"])
    require(
        totals["players"] >= D["player_observations_min"]
        and totals["partial"] + totals["visible"] >= D["ball_positives_min"]
        and totals["absent"] >= D["ball_absent_min"],
        "Insufficient observations: " + str(totals),
    )
    print("Verified", dict(totals), "partial target", D["partial_target"])
    return paths, selection["games"], labels


def fraction(n, d):
    return n / d if d else None


def rates(c):
    r = {k: c[k] for k in ("tp", "fp", "fn")}
    r.update(c)
    r.update(
        precision=fraction(c["tp"], c["tp"] + c["fp"]),
        recall=fraction(c["tp"], c["tp"] + c["fn"]),
    )
    if "players" in c:
        for k in (
            "official_fp",
            "unmatched",
            "ambiguous_refs",
            "ambiguous_overlap",
            "bench_overlap",
            "spectator_overlap",
            "baseline_losses",
            "baseline_gains",
            "small",
            "crowded",
            "inbound",
            "boundary",
            "small_hits",
            "crowded_hits",
            "inbound_hits",
            "boundary_hits",
        ):
            r[k] = c[k]
        r["mean_iou"] = fraction(c["iou_sum"], c["tp"])
    else:
        for k in (
            "visible",
            "partial",
            "visible_hits",
            "partial_hits",
            "occluded",
            "occluded_outputs",
            "unresolved",
            "unresolved_outputs",
            "absent",
            "absent_fp",
            "fallback_calls",
            "missing",
            "wrong",
        ):
            r[k] = c[k]
        r["absent_fpr"] = fraction(c["absent_fp"], c["absent"])
        for radius in (8, 16, 32):
            k = f"hit{radius}"
            r[k] = c[k]
            r[f"recall{radius}"] = fraction(c[k], c["positives"])
            r[f"precision{radius}"] = fraction(c[k], c["tp"] + c["fp"])
    return r


def evaluate(labels, outputs):
    sums = {k: Counter() for k in ("base", "rescue", "native", "fallback")}
    for lab, row in zip(labels, outputs, strict=True):
        require(
            (lab["frame"], lab["source_pts"]) == (row["frame"], row["source_pts"]),
            "Cache order mismatch",
        )
        if "truth" in lab:
            require(row["rescue"][: len(row["base"])] == row["base"], "Lost incumbent")
            a, old = people(lab["truth"], row["base"])
            b, new = people(lab["truth"], row["rescue"])
            b.update(baseline_losses=len(old - new), baseline_gains=len(new - old))
            sums["base"].update(a)
            sums["rescue"].update(b)
        native = row["native"]
        require((native is None) == ("extra" in row), "Invalid fallback invocation")
        first, second = route(native, lambda row=row: row["extra"])
        require(first == native, "Native below threshold")
        sums["native"].update(balls(lab, first))
        sums["fallback"].update(balls(lab, second))
        sums["fallback"]["fallback_calls"] += int(first is None)
    return sums


def ball_gate(before, after):
    # The same paired rows supply both denominators. Compare integer counts
    # so a gain of exactly five points passes even at a binary rounding edge.
    return (
        100 * (after["tp"] - before["tp"]) >= B["recall_gain_pp"] * before["positives"]
        and (after["precision"] or 0) >= B["precision_floor"]
        and 100 * (after["absent_fp"] - before["absent_fp"])
        <= B["absent_fpr_increase_pp"] * before["absent"]
    )


def report(games, labels, outputs):
    require(len(outputs) == len(games), "Wrong cache game count")
    per = {}
    total = {k: Counter() for k in ("base", "rescue", "native", "fallback")}
    for g, truth, pred in zip(games, labels, outputs, strict=True):
        require(pred["sha256"] == g["sha256"], "Wrong recording")
        stats = evaluate(truth, pred["frames"])
        per[g["game_id"]] = {k: rates(v) for k, v in stats.items()}
        for k, v in stats.items():
            total[k].update(v)
    pooled = {k: rates(v) for k, v in total.items()}
    a, b, c = (pooled[k] for k in ("rescue", "native", "fallback"))
    return {
        "per_game": per,
        "pooled": pooled,
        "player_gate": a["recall"] >= P["intermediate_recall"]
        and (a["precision"] or 0) >= P["precision_floor"]
        and a["baseline_losses"] == 0,
        "ball_gate": ball_gate(b, c),
    }


def bootstrap(results, seed):
    """Paired game resampling, never adjacent frames as independent units."""
    rows = list(results["per_game"].values())
    idx = np.random.default_rng(seed).integers(len(rows), size=(2000, len(rows)))
    out = {}
    for a, b in (("base", "rescue"), ("native", "fallback")):
        for metric, den in (
            ("recall", "fn"),
            ("precision", "fp"),
            ("absent_fpr", "absent"),
        ):
            if a == "base" and den == "absent":
                continue
            ratios = []
            for key in (a, b):
                values = [r[key] for r in rows]
                n = np.array(
                    [v["tp" if den != "absent" else "absent_fp"] for v in values]
                )[idx].sum(1)
                d = np.array([v[den] for v in values])[idx].sum(1)
                with np.errstate(invalid="ignore"):
                    ratios.append(n / (d if den == "absent" else n + d))
            delta = ratios[1] - ratios[0]
            good = delta[np.isfinite(delta)]
            out[b + "_" + metric] = {
                "valid": len(good),
                "delta95": np.quantile(good, [0.025, 0.975]).tolist()
                if len(good)
                else None,
            }
    return out


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("sample", "preflight", "collect", "score"))
    cli.add_argument("manifest", type=Path)
    args = cli.parse_args(argv)
    path = args.manifest.resolve()
    start = perf_counter()
    if args.action == "sample":
        require(
            path.is_relative_to(Path("runs").resolve()), "Use ignored runs/ directory"
        )
        return prepare(path, True)
    pin = digest(path)
    paths, games, labels = prepare(path)
    require(digest(path) == pin, "Changed manifest")
    require(path.is_relative_to(Path("runs").resolve()), "Use ignored runs/ directory")
    import av
    import cv2

    from evaluation import prospective_capture as capture
    from evaluation.multigame import git

    cfg = read(path, pin)
    files, pins = capture.resources(path.parent, cfg)
    require(
        hashlib.sha256(
            json.dumps(read(Path("configs/confidence.json")), sort_keys=True).encode()
        ).hexdigest()
        == "6f6cf20b125be1c48eba2dfc071e77ff1a0dcc09fc125f3194ff78f388e6de5f",
        "Changed confidence bins",
    )
    if args.action == "preflight":
        print("Frozen assets verified")
        return
    out = cache_dir(path.parent, cfg, pin)
    identity = {
        "protocol": protocol_id(cfg),
        "manifest": pin,
        "assets": pins,
        "backend": "opencv-cpu",
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "av": av.__version__,
        "revision": git("rev-parse", "HEAD"),
        "sources": {
            str(f): digest(f)
            for pattern in (
                "evaluation/*.py",
                "adapters/*.py",
                "identification/*.py",
                "configs/*.py",
                "configs/confidence.json",
            )
            for f in Path().glob(pattern)
        },
    }
    if args.action == "collect":
        out.mkdir(exist_ok=False)
        outputs, timing = capture.collect(files, paths, games)
        require(
            digest(path) == pin and capture.resources(path.parent, cfg)[1] == pins,
            "Input drift",
        )
        write(out / "outputs.json", outputs)
        write(
            out / "complete.json",
            {
                "identity": identity,
                "sha256": digest(out / "outputs.json"),
                "timings": timing,
                "wall_s": perf_counter() - start,
                "peak_vram_mib": None,
            },
        )
        print("Cached", out)
    else:
        cache = read(out / "complete.json")
        require(cache["identity"] == identity, "Cache or software drift")
        outputs = read(out / "outputs.json", cache["sha256"])
        data = report(games, labels, outputs)
        data.update(
            paired=bootstrap(data, cfg["seed"]),
            collection=cache,
            score_wall_s=perf_counter() - start,
        )
        dest = out / "result.json"
        if dest.exists():
            old = read(dest)
            require(
                all(old[k] == v for k, v in data.items() if k != "score_wall_s"),
                "Replay drift",
            )
        else:
            write(dest, data)
        print(json.dumps(data["pooled"], indent=2), dest)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, TypeError, OSError, IndexError) as exc:
        raise SystemExit(f"Stopped: {exc}") from exc
