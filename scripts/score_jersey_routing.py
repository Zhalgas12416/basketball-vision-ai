"""Offline scoring of fresh routing runs and cached policy sweeps."""
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, replace
import json
from statistics import median

import numpy as np

from scripts.benchmark_jerseys import parse, prepare, switches
from configs import config as c
from identification.jersey_router import evidence, interruptions, route
from scripts.run_jersey_routing import arguments, policies


def sweeps():
    options = policies()
    for field, values in (
            ("detail", c.JERSEY_DETAIL_SWEEP),
            ("margin", c.JERSEY_MARGIN_SWEEP),
            ("correlation", c.JERSEY_CORRELATION_SWEEP),
            ("floor", [c.JERSEY_AMBIGUOUS_FLOOR])):
        for value in values:
            options[f"{field}_{value}"] = replace(options["filtered"], **{field: value})
    return options


def bootstrap(groups):
    """Resample complete team-number histories, retaining correlated frames."""
    data = np.asarray(list(groups.values()), dtype=float)  # players x (correct, total)
    idx = np.random.default_rng(49).integers(len(data), size=(5000, len(data)))
    totals = data[idx].sum(axis=1)
    return np.quantile(totals[:, 0]/totals[:, 1], [.025, .975]).tolist()


def cluster_counts(labels, correct):
    counts = defaultdict(lambda: np.zeros(2))
    for key, player in labels.items():
        counts[player] += (int(key in correct), 1)
    return counts


def metrics(log, mapping, labels, parts, teams, *, retrospective=False):
    """Count pre-stitch digit reads separately from post-stitch identities."""
    accepted = {k for k in labels if log[k]["answer"] is not None}
    hits = sum(log[k]["answer"] == labels[k][1] for k in accepted)
    assigned = labels.keys() & mapping.keys()
    correct = {k for k in assigned if mapping[k].split("-")[0] == "#".join(labels[k])}
    histories = defaultdict(list)
    for k in sorted(labels):
        histories[labels[k]].append(mapping.get(k))
    fragments = 0
    for ids in histories.values():
        runs = sum(x is not None and (i == 0 or ids[i-1] is None)
                   for i, x in enumerate(ids))
        fragments += max(0, runs-1)
    # First vote supporting a final stitched ID, from segment entry.
    # Include batching wait. Withheld identities never receive a delay of zero.
    relevant = {log[k]["segment"] for k in correct}
    delays = {}
    available = defaultdict(float)
    for k in sorted(log):
        item = log[k]
        part = item["segment"]
        available[part] = max(available[part], item["available_s"])
        digits = item["confirmed"]
        if (part in relevant and digits and k in mapping and
                mapping[k].split("-")[0] == f"{teams[part]}#{digits}"):
            ready = max(available[part], parts[part][-1].timestamp_s) if retrospective else available[part]
            delays.setdefault(part, ready-parts[part][0].timestamp_s)
    n = len(labels)
    counts = cluster_counts(labels, correct)
    return dict(samples=len(log), labelled=n, players=len(counts),
                reads=len(accepted), exact=hits, accuracy=hits/n,
                precision=hits/len(accepted) if accepted else None,
                assigned=len(assigned), correct=len(correct), wrong=len(assigned-correct),
                coverage=len(assigned)/n, correct_rate=len(correct)/n,
                correct_rate_ci95=bootstrap(counts),
                switches=switches(labels, mapping), fragments=fragments,
                labelled_segments=len({log[k]["segment"] for k in labels}),
                confirmed_segments=len(delays),
                median_confirmation_s=median(delays.values()) if delays else None,
                inputs=sum(x["batch"] is not None for x in log.values()),
                batches=max(x["batch"] or 0 for x in log.values()),
                actions=dict(Counter(x["action"] for x in log.values())),
                checks=dict(Counter(x["check"] for x in log.values())),
                events=dict(Counter(x["event"] for x in log.values()))), counts


def compare(records, groups):
    baseline = records["hybrid"]
    for name, result in records.items():
        result["inputs_saved"] = baseline["inputs"] - result["inputs"]
        result["batches_saved"] = baseline["batches"] - result["batches"]
        differences = {k: (v[0]-groups["hybrid"][k][0], v[1])
                       for k, v in groups[name].items()}
        result["paired_delta_ci95"] = bootstrap(differences)


def frontier(records, time):
    """Minimize seconds, maximize correctly assigned sightings."""
    return [k for k, a in records.items() if not any(
        b[time] <= a[time] and b["correct"] >= a["correct"]
        and (b[time] < a[time] or b["correct"] > a["correct"])
        for b in records.values())]


def replay(parts, teams, crops, labels, cache):
    features = evidence(crops)
    flags = interruptions(parts, crops)
    records, groups, decisions = {}, {}, {}
    for name, policy in sweeps().items():
        log, mapping, conflicts = route(parts, teams, crops, policy, cached=cache,
                                        features=features, occlusions=flags)
        result, counts = metrics(log, mapping, labels, parts, teams, retrospective=bool(policy.top))
        result.update(conflicts=conflicts, policy=asdict(policy))
        records[name], groups[name], decisions[name] = result, counts, log
    compare(records, groups)
    return records, decisions


def read_fresh(folder, samples, split, policy):
    summary = json.loads((folder/"summary.json").read_text())
    if summary["split"] != split or summary["policy"] != asdict(policy):
        raise ValueError("Policy or split changed since timing")
    log, mapping = {}, {}
    with (folder/"decisions.csv").open(newline="") as f:
        for item in csv.DictReader(f):
            key = int(item["frame_id"]), item["temp_track_id"]
            if key in log:
                raise ValueError("Duplicate routing event")
            for field in ("answer", "confirmed", "raw", "identity"):
                item[field] = item[field] or None
            item["batch"] = int(item["batch"]) if item["batch"] else None
            item["available_s"] = float(item["available_s"])
            log[key] = item
            if item["identity"]:
                mapping[key] = item["identity"]
    if log.keys() != samples.keys() or len(log) != summary["samples"]:
        raise ValueError("Unpaired sample")
    return summary, log, mapping


def save_table(folder, report):
    """Flat metrics for reviewing accuracy, delay and memory together."""
    rows = []
    for source in ("calibration_cached", "evaluation_cached", "fresh"):
        for name, values in report.get(source, {}).items():
            row = {"source": source, "policy": name}
            for field, value in values.items():
                if not isinstance(value, (dict, list)):
                    row[field] = value
            for interval in ("correct_rate_ci95", "paired_delta_ci95"):
                row[interval+"_low"], row[interval+"_high"] = values[interval]
            if source == "fresh":
                row.update(values["timing"])
                row["cold_frontier"] = name in report["cold_frontier"]
                row["warm_frontier"] = name in report["warm_frontier"]
                for field, count in values["replay_mismatches"].items():
                    row["changed_"+field] = count
            rows.append(row)
    columns = list(dict.fromkeys(k for row in rows for k in row))
    name = "comparison.csv" if "fresh" in report else "replay.csv"
    with (folder/name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(args, cached_only=False):
    parts, teams, crops, original = prepare(args)
    labels = parse(args.labels, crops.keys(), truth=True)
    cached = parse(args.cached/"native2.csv", crops.keys())
    report = {"split": args.split}
    for period in ("calibration", "evaluation"):
        def included(fid):
            return (fid < args.split) == (period == "calibration")

        groups = {i: [r for r in g if included(r.frame_id)] for i, g in parts.items()}
        samples = {k: v for k, v in crops.items() if included(k[0])}
        truth = {k: labels[k] for k in sorted(labels) if k in samples}
        if not truth:
            raise ValueError("Need readable observations in each period")
        records, decisions = replay(groups, teams, samples, truth, cached)
        if any(d["answer"] != original[k] for k, d in decisions["template"].items()):
            raise ValueError("Template reference mismatch")
        report[period+"_cached"] = records
    args.out.mkdir(parents=True, exist_ok=True)
    if not cached_only:
        measured, clusters = {}, {}
        for name, policy in policies().items():
            summary, log, mapping = read_fresh(args.out/name, samples, args.split, policy)
            result, clusters[name] = metrics(log, mapping, truth, groups, teams, retrospective=bool(policy.top))
            if result["inputs"] != summary["inputs"] or result["batches"] != summary["batches"]:
                raise ValueError("Inference count mismatch")
            earlier = decisions[name]
            mismatches = {field: sum(log[k][field] != earlier[k][field] for k in log)
                          for field in ("answer", "raw", "action", "identity")}
            times = summary["times"]
            total = times["total_s"]
            result.update(replay_mismatches=mismatches, conflicts=summary["conflicts"],
                          total_s=total, warm_s=total-times["model_load_s"],
                          crops_per_s=len(log)/total, timing=times)
            measured[name] = result
        compare(measured, clusters)
        report.update(fresh=measured, cold_frontier=frontier(measured, "total_s"),
                      warm_frontier=frontier(measured, "warm_s"))
    save_table(args.out, report)
    dest = "replay.json" if cached_only else "comparison.json"
    (args.out/dest).write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    args = arguments(scoring=True)
    evaluate(args, args.cached_only)
