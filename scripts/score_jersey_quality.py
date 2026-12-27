"""Evaluate saved predictions with independent visibility and digit annotations."""
import csv
import json
from collections import Counter, defaultdict
from time import perf_counter

import numpy as np
from visualization.jersey_quality import save_sheet, tile

from adapters.track_cache import read_tracks
from scripts.benchmark_jerseys import fallback, parse, prepare, score, switches
from identification.jersey_quality import assess
from identification.jersey_variants import features, foreground
from scripts.measure_jersey_quality import READERS, VARIANTS, arguments

CATEGORIES = ("readable", "partial", "unreadable", "number-not-visible")


def overlap(row, others):
    """Maximum fraction of target torso covered by another player box."""
    x, y, r, b = row.bbox_xyxy
    top, bottom = y+.16*(b-y), y+.46*(b-y)
    ratios = []
    for other in others:
        if other.temp_track_id == row.temp_track_id:
            continue
        l, t, u, v = other.bbox_xyxy
        area = max(0, min(r, u)-max(x, l)) * max(0, min(bottom, v)-max(top, t))
        ratios.append(area/((r-x)*(bottom-top)))
    return max(ratios, default=0.)


def classification(keep, positives):
    tp = len(keep & positives)
    return dict(accepted=len(keep), false_accept=len(keep-positives),
                false_reject=len(positives-keep), recall=tp/len(positives),
                precision=tp/len(keep) if keep else None,
                f1=2*tp/(len(keep)+len(positives)))


def cut(values, train, positives):
    """Maximize calibration F1, breaking ties toward fewer accepted crops."""
    options = []
    for threshold in {values[k] for k in train}:
        selected = {k for k in train if values[k] >= threshold}
        options.append((classification(selected, positives)["f1"], threshold))
    return max(options)


def rank(parts, allowed, values, limit=3):
    selected = set()
    for group in parts.values():
        keys = [(r.frame_id, r.temp_track_id) for r in group]
        candidates = [k for k in keys if k in allowed]
        selected.update(sorted(candidates, key=lambda k: (-values[k], k))[:limit])
    return selected


def breakdown(pred, visibility, labels):
    rows = {}
    for category in CATEGORIES:
        keys = [k for k in pred if visibility[k] == category]
        rows[category] = dict(total=len(keys), reads=sum(pred[k] is not None for k in keys),
                              tens=sum(pred[k] == "10" for k in keys),
                              wrong=sum(pred[k] not in (None, labels[k][1]) for k in keys)
                              if category == "readable" else None)
    return rows


def evaluate(args):
    start = perf_counter()
    parts, teams, crops, original = prepare(args)
    prepare_s = perf_counter()-start
    visibility = {}
    with args.visibility.open(newline="") as file:
        for row in csv.DictReader(file):
            key = int(row["frame_id"]), row["temp_track_id"]
            if key in visibility or row["visibility"] not in CATEGORIES:
                raise ValueError("Duplicate key or invalid category")
            visibility[key] = row["visibility"]
    labels = parse(args.labels, crops.keys(), truth=True)
    if (visibility.keys() != crops.keys() or
            {k for k in visibility if visibility[k] == "readable"} != labels.keys()):
        raise ValueError("Expected one visibility label per sample and digits for readable crops")
    train = {k for k in crops if k[0] < args.split}
    test = crops.keys()-train
    positives = labels.keys() & train
    truth = {k: labels[k] for k in sorted(test & labels.keys())}
    if not positives or not truth:
        raise ValueError("Both periods require readable examples")
    # Remove early observations from voting, motion and overlap conflict handling.
    parts = {i: [r for r in group if r.frame_id >= args.split] for i, group in parts.items()}
    by_frame = defaultdict(list)
    for r in read_tracks(args.run/"tracks.parquet"):
        if r.label == "player":
            by_frame[r.frame_id].append(r)
    values = defaultdict(dict)
    for k, (patch, _, _) in crops.items():
        group = by_frame[k[0]]
        row = next(r for r in group if r.temp_track_id == k[1])
        data = features(patch)
        data.update(occupancy=foreground(patch).mean(), clear_area=1-overlap(row, group))
        for name, value in data.items():
            values[name][k] = float(value)
    for feature in ("sobel", "edges", "laplacian"):
        scales = [max(1e-6, np.median([values[n][k] for k in train]))
                  for n in ("detail", feature)]
        values["detail_"+feature] = {k: values["detail"][k]/scales[0]
                                     + values[feature][k]/scales[1] for k in crops}
    report = dict(split=args.split, calibration=len(train), evaluation=len(test),
                  labelled=len(truth), raw_switches=switches(truth, {}),
                  visibility=dict(Counter(visibility[k] for k in test)),
                  calibration_results={}, filters={}, readers={})
    for name, column in values.items():
        f1, threshold = cut(column, train, positives)
        report["calibration_results"][name] = dict(f1=f1, threshold=threshold)
        keep = {k for k in test if column[k] >= threshold}
        report["filters"][name] = classification(keep, truth.keys())
    passed = {k for k in test if assess(crops[k][0])[1] == "accepted"}
    masks = dict(native=test, filtered=passed, top3=rank(parts, test, values["detail"]),
                 filtered_top3=rank(parts, passed, values["detail"]))
    times_path = args.out/"timings.json"
    timings = json.loads(times_path.read_text()) if times_path.exists() else {}
    if timings and timings["model"]["split"] != args.split:
        raise ValueError("Wrong timing split")
    report["timings"] = timings
    report["prepare_both_periods_s"] = prepare_s
    cached = parse(args.cached/"native2.csv", crops.keys())
    sources = dict(template=original, vlm=cached, hybrid=fallback(original, cached, crops))
    for name, selected in masks.items():
        report["filters"][name] = classification(selected, truth.keys())
        for mode in READERS:
            pred = {k: sources[mode][k] if k in selected else None for k in test}
            key = name+"_"+mode
            report["readers"][key] = dict(score(parts, teams, pred, truth),
                                          categories=breakdown(pred, visibility, truth),
                                          source="cached")
    for kind in (*VARIANTS, "filtered"):
        for mode in READERS:
            key = kind+"_"+mode
            if key not in timings:
                continue
            pred = parse(args.out/(key+".csv"), test)
            if mode == "template" and kind == "native" and any(
                    pred[k] != original[k] for k in test):
                raise ValueError("Native baseline mismatch")
            if kind == "filtered" and (timings[key]["accepted"] != len(passed)
                                       or any(pred[k] for k in test-passed)):
                raise ValueError("Inconsistent gate")
            start = perf_counter()
            metrics = score(parts, teams, pred, truth)
            timings[key]["crop_to_scored_id_s"] = timings[key]["seconds"] + (perf_counter()-start)
            report["readers"][key] = dict(metrics, categories=breakdown(pred, visibility, truth),
                                          source="measured")
    args.out.mkdir(exist_ok=True, parents=True)
    if "filtered_hybrid" in timings:
        # Filtering only misses uses exactly the same VLM batches as filtering
        # both readers. Restore template hits excluded by the full gate.
        filtered = parse(args.out/"filtered_hybrid.csv", test)
        restored = {k: original[k] or filtered[k] for k in test}
        result = score(parts, teams, restored, truth)
        result.update(categories=breakdown(restored, visibility, truth),
                      source="replay", vlm_inputs=timings["filtered_hybrid"]["vlm_inputs"])
        report["readers"]["fallback_only"] = result
    if "native_vlm" in timings:
        native = parse(args.out/"native_vlm.csv", test)
        groups = {}
        for name in ("laplacian", "brightness", "resolution", "clear_area"):
            column = values[name]
            threshold = float(np.median([column[k] for k in train]))
            groups[name] = {"median": threshold}
            for side in ("below", "at_or_above"):
                selected = {k: native[k] for k in test if (column[k] < threshold) == (side == "below")}
                groups[name][side] = breakdown(selected, visibility, truth)
        report["proxies"] = groups
    tiles, page = [], 0
    for k in sorted(test):
        patch = crops[k][0]
        tiles.append(tile(patch, k, *assess(patch)))
        if len(tiles) == 25:
            save_sheet(args.out, tiles, page)
            page += 1
    if tiles:
        save_sheet(args.out, tiles, page)
    (args.out/"quality.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    evaluate(arguments(scoring=True))
