"""Replay native observations and compare opt-in team policies offline."""
import argparse
import csv
from itertools import groupby
import json
from pathlib import Path
import sys
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq

from configs.team_classification import CANDIDATE
from identification.team_clustering import METHODS
from identification.team_metrics import evaluate
from identification.team_prototypes import baseline, classify
from identification.team_temporal import Temporal
from identification.team_stress import stresses
from identification.uniform_features import REGIONS, SPACES
from scripts.team_data import annotate, load_rows, reference, sources
from visualization.team_debug import render


def policies(masks=False):
    yield "legacy", None
    yield "candidate", CANDIDATE
    for key, values in dict(region=REGIONS, space=SPACES, method=METHODS,
                            temporal=Temporal.METHODS, metric=("cosine","mahalanobis"),
                            aggregation=("frame","segment"), gate=[False], adapt=[True],
                            minimum=[.6,.75], threshold=[.51,.55,.65,.70,.80]).items():
        for v in values:
            if v != CANDIDATE[key] and (v != "masked" or masks):
                yield f"{key}={v}", dict(CANDIDATE, **{key:v})
    yield "histogram_BC", dict(CANDIDATE, space="histogram", metric="bhattacharyya")


def sweep(rows, policy):
    for _, group in groupby(rows, lambda r:r["clip_id"]):
        clip = list(group)
        yield from baseline(clip) if policy is None else classify(clip, **policy)


def score(rows):
    m = evaluate(rows)
    m["best_permutation_correct"] = 0
    for s in m["per_clip"].values():
        c = s["confusion"]
        m["best_permutation_correct"] += max(s["correct"], c["A"]["B"]+c["B"]["A"])
    eligible = [r for r in rows if r["baseline"] is not None and r["team"] in ("A","B")]
    m["eligible_ocr_proxy"] = len(eligible)
    m["nonplayer_ocr_proxy"] = sum(r["truth"]=="NONPLAYER" for r in eligible)
    return m


def frontier(table):
    def dominates(a,b):
        x = ("accuracy","coverage","ms_per_row")
        return (a["accuracy"] >= b["accuracy"] and a["coverage"] >= b["coverage"]
                and a["ms_per_row"] <= b["ms_per_row"] and any(a[k]!=b[k] for k in x))
    for r in table:
        r["pareto"] = r["accuracy"] is not None and not any(dominates(q,r) for q in table)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=lambda v:v.item()))


def export(path, table):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for r in table for k in r)))
        writer.writeheader()
        writer.writerows(table)


def peak_mib():
    if sys.platform == "win32":
        import ctypes as ct
        counters = (ct.c_size_t * 12)()
        handle = ct.c_void_p(ct.windll.kernel32.GetCurrentProcess())
        if ct.windll.psapi.GetProcessMemoryInfo(handle, counters, ct.sizeof(counters)):
            return counters[8//ct.sizeof(ct.c_size_t)] / 2**20
        return None
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=="darwin" else 1024)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest",type=Path)
    cli.add_argument("--labels",type=Path)
    cli.add_argument("--tracks",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    choice = cli.add_mutually_exclusive_group()
    choice.add_argument("--policy",default="candidate",help="Export a named comparison policy")
    choice.add_argument("--baseline",action="store_true",help="Export legacy predictions instead")
    cli.add_argument("--benchmark",action="store_true")
    cli.add_argument("--render",action="store_true")
    args = cli.parse_args()
    t0 = perf_counter()
    clips = sources(args.manifest)
    end = {c:max((t for t,_,flag in frames.values() if flag),default=-1.)
           for c,frames in clips.items()}
    variants = dict(policies(args.tracks is not None))
    selected = "legacy" if args.baseline else args.policy
    if selected not in variants:
        cli.error("Unknown policy. Choose " + ", ".join(variants))
    if not args.benchmark:
        variants = {selected:variants[selected]}
    specs = sorted({(p["region"],p["space"]) for p in variants.values() if p})
    rows,cost = load_rows(clips,specs,tracks=args.tracks)
    if not rows:
        cli.error("No player observations in manifest")
    prep = perf_counter()-t0
    labels = reference(args.labels) if args.labels else {}
    annotate(rows,labels)
    for r in rows:
        r["phase"] = ("calibration" if r["calibration"] else
                      "evaluation" if r["timestamp_s"]>end[r["clip_id"]] else "early_replay")
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    later = {(c,f) for c,frames in clips.items() for f,(t,_,_) in frames.items() if t>end[c]}
    metrics = dict(calibration_end_s=end, rows=len(rows), preparation_s=prep, methods={},
                   reference_players=sum(r["truth"] in ("A","B") for k in later for r in labels.get(k,[])),
                   timing="CPU classification and descriptor only, shared decode/tracking excluded",
                   gpu_used=False)
    table = []
    for name, policy in variants.items():
        tic = perf_counter()
        result = list(sweep(rows,policy))
        elapsed = perf_counter()-tic
        spec = (policy["region"],policy["space"]) if policy else "baseline"
        seconds = elapsed+cost[spec]
        ev = [r for r in result if r["phase"]=="evaluation"]
        stats = score(ev)
        dev = score([r for r in result if r["calibration"]])
        metrics["methods"][name] = dict(evaluation=stats, calibration=dev, policy=policy,
                                        descriptor_s=cost[spec],classification_s=elapsed)
        keys = ("labelled","correct","wrong","assigned","accuracy","precision","coverage",
                "macro_f1","best_permutation_correct","other","other_assigned","switches",
                "ari","nmi","brier","ece","eligible_ocr_proxy","nonplayer_ocr_proxy")
        table.append(dict(method=name,calibration_accuracy=dev["accuracy"],
                          ms_per_row=1000*seconds/len(rows),rows_per_s=len(rows)/seconds,
                          **{k:stats[k] for k in keys}))
        if name == selected:
            output = result
        if name in (selected,"legacy"):
            metrics["methods"][name]["strata"] = {
                k:{str(v):score([r for r in ev if r.get(k)==v]) for v in sorted(
                    {r.get(k) for r in ev if r["truth"] in ("A","B")},key=str)}
                for k in ("blur","visibility","orientation","lighting","uncertainty","active")}
    if args.benchmark and labels:
        oracle,_ = load_rows(clips, [("adaptive","hsv")], oracle=labels)
        annotate(oracle,labels)
        metrics["manual_boxes_known_ids"] = {
            name:score([r for r in sweep(oracle,p) if (r["clip_id"],r["frame_id"]) in later])
            for name,p in [("legacy",None),("candidate",dict(CANDIDATE,gate=False))]}
    if args.benchmark:
        metrics["synthetic"] = stresses()
        metrics["initialization"] = {}
        for c,frames in clips.items():
            clip = [r for r in rows if r["clip_id"]==c]
            times = sorted(t for t,_,flag in frames.values() if flag)
            metrics["initialization"][c] = []
            for cutoff in times:
                prefix = [dict(r,calibration=r["calibration"] and r["timestamp_s"]<=cutoff)
                          for r in clip]
                replay = classify(prefix,**CANDIDATE)
                metrics["initialization"][c].append(dict(
                    cutoff_s=cutoff,elapsed_s=cutoff-times[0],
                    initialized=bool(replay and replay[0]["version"]),
                    evaluation=score([r for r in replay if r["phase"]=="evaluation"])))
    frontier(table)
    export(out/"team_comparison.csv",table)
    export(out/"team_ablation.csv",[dict(r,**(variants[r["method"]] or {})) for r in table])
    versions = {}
    timeline = []
    for r in output:
        versions.setdefault(r["clip_id"],{}).setdefault(r.get("version",0),
            dict(first_replay_s=r["timestamp_s"], centers=r.get("prototypes")))
        timeline.append({k:v for k,v in r.items() if k not in ("vectors","prototypes","baseline")})
    export(out/"team_timeline.csv",timeline)
    pq.write_table(pa.table({k:[r.get(k) for r in timeline] for k in dict.fromkeys(
        k for r in timeline for k in r)}),out/"team_timeline.parquet")
    dump(out/"team_prototypes.json",dict(policy=variants[selected],versions=versions,fit_end_s=end))
    if args.render:
        render(out,output,{(c,f):p for c,g in clips.items() for f,(_,p,_) in g.items()},table)
    metrics.update(total_run_s=perf_counter()-t0, peak_process_mib=peak_mib(), exported=selected)
    dump(out/"team_metrics.json",metrics)
    print(out,len(rows),metrics["total_run_s"],metrics["peak_process_mib"])


if __name__ == "__main__":
    main()
