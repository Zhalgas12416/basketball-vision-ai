"""Paired Layer 2 execution from native stills and a frozen sampling manifest."""
import argparse
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

from scripts.benchmark_jerseys import prepare
from configs import config as c
from identification.jersey_ocr import load_smolvlm
from identification.jersey_router import Policy, interruptions, route


def policies():
    base = Policy()
    tighter = replace(base, detail=c.JERSEY_ROUTE_DETAIL)
    return {
        "template": Policy(reader="template"),
        "vlm": Policy(reader="vlm"),
        "hybrid": Policy(detail=0.),
        "filtered": base,
        "fixed": replace(base, temporal="fixed"),
        "adaptive": replace(base, temporal="adaptive"),
        "tighter": tighter,
        "adaptive_tighter": replace(tighter, temporal="adaptive"),
        "top3": replace(base, top=c.JERSEY_TOP_K),
    }


def arguments(scoring=False):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "reference", "templates", "native", "weights", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--split", type=int, required=True)
    if scoring:
        parser.add_argument("--cached-only", action="store_true")
        parser.add_argument("--labels", type=Path, required=True)
        parser.add_argument("--cached", type=Path, required=True)
    else:
        parser.add_argument("--policy", choices=policies(), required=True)
    return parser.parse_args()


def run(args):
    policy = policies()[args.policy]
    out = args.out/args.policy
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    parts, teams, crops, original = prepare(args, start=args.split)
    flags = interruptions(parts, crops) if policy.temporal != "off" else set()
    times = dict(preprocess_s=perf_counter()-start, model_load_s=0., vlm_s=0.,
                 peak_allocated_mib=0., peak_reserved_mib=0.)
    diagnostics = {}
    reader = None
    if policy.reader != "template":
        loading = perf_counter()
        import torch
        gpu = torch.cuda
        gpu.reset_peak_memory_stats()
        model = load_smolvlm(args.weights, diagnostics=diagnostics, single_tile=True)
        gpu.synchronize()
        times["model_load_s"] = perf_counter()-loading

        def reader(batch):
            before = perf_counter()
            answers = model(batch)
            gpu.synchronize()
            times["vlm_s"] += perf_counter()-before
            return answers

    before = perf_counter()
    log, mapping, conflicts = route(parts, teams, crops, policy, reader=reader,
                                    occlusions=flags, timing=times)
    times["route_s"] = perf_counter()-before
    times["total_s"] = perf_counter()-start
    if reader is not None:
        times.update(peak_allocated_mib=gpu.max_memory_allocated()/2**20,
                     peak_reserved_mib=gpu.max_memory_reserved()/2**20)
    if policy.reader == "template" and any(log[k]["answer"] != original[k] for k in crops):
        raise ValueError("Original template predictions differ")
    rows = [dict(frame_id=k[0], temp_track_id=k[1], **v) for k, v in log.items()]
    with (out/"decisions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (out/"identities.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_id", "temp_track_id", "identity"])
        for key, identity in sorted(mapping.items()):
            writer.writerow([*key, identity])
    summary = dict(samples=len(rows), split=args.split, policy=asdict(policy), model=diagnostics,
                   conflicts=conflicts, times=times, inputs=sum(bool(r["batch"]) for r in rows),
                   batches=max(r["batch"] or 0 for r in rows))
    (out/"summary.json").write_text(json.dumps(summary, indent=2))
    print(args.policy, summary["inputs"], "VLM inputs,", round(times["total_s"], 2), "seconds",
          flush=True)


if __name__ == "__main__":
    run(arguments())
