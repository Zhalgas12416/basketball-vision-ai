"""Run disconnected. Time native held-out crops through preprocessing and recognition."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

from PIL import Image

from scripts.benchmark_jerseys import prepare
from identification.jersey_ocr import load_smolvlm, match_template
from identification.jersey_quality import assess
from identification.jersey_variants import variant

VARIANTS = ("native", "adaptive", "masked", "upscale", "sharpen", "clahe")
READERS = ("template", "vlm", "hybrid")


def arguments(scoring=False):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "reference", "templates", "native", "weights", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--split", required=True, type=int)
    if scoring:
        for name in ("visibility", "labels", "cached"):
            parser.add_argument("--"+name, required=True, type=Path)
    return parser.parse_args()


def predict(crops, kind, mode, reader):
    result = dict.fromkeys(crops)
    pending = []
    accepted = 0
    for key, (patch, height, examples) in crops.items():
        if kind == "filtered":
            if assess(patch)[1] != "accepted":
                continue
        else:
            patch = variant(patch, kind)
        accepted += 1
        if mode != "vlm":
            result[key] = match_template(patch, height * (2 if kind == "upscale" else 1),
                                         examples)[0]
        if mode != "template" and result[key] is None:
            pending.append((key, patch, examples))
    for start in range(0, len(pending), 2):
        group = pending[start:start+2]
        answers = reader([item[1] for item in group])
        for (key, _, examples), answer in zip(group, answers, strict=True):
            if mode == "vlm" or answer in {d for d, _, _ in examples}:
                result[key] = answer
    return result, accepted, len(pending)


def main():
    import torch
    args = arguments()
    args.out.mkdir(parents=True, exist_ok=True)
    crops = {k: c for k, c in prepare(args)[2].items() if k[0] >= args.split}
    if not crops:
        raise ValueError("No observations after split")
    gpu = torch.cuda
    info = {}
    start = perf_counter()
    reader = load_smolvlm(args.weights, diagnostics=info, single_tile=True)
    gpu.synchronize()
    info.update(load_s=perf_counter()-start, split=args.split, samples=len(crops))
    info["solid_controls"] = reader([Image.new("RGB", (96, 96), c) for c in ("white", "gray")])
    first = next(iter(crops.values()))
    match_template(*first)
    times = {"model": info}
    for kind in (*VARIANTS, "filtered"):
        for mode in READERS:
            name = kind + "_" + mode
            gpu.synchronize()
            gpu.reset_peak_memory_stats()
            start = perf_counter()
            result, accepted, calls = predict(crops, kind, mode, reader)
            gpu.synchronize()
            elapsed = perf_counter()-start
            times[name] = dict(seconds=elapsed, accepted=accepted, vlm_inputs=calls,
                               batches=(calls+1)//2, ms_per_input=elapsed*1000/len(crops),
                               reserved_mib=gpu.max_memory_reserved()/2**20 if calls else 0,
                               allocated_mib=gpu.max_memory_allocated()/2**20 if calls else 0)
            with (args.out / (name+".csv")).open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["frame_id", "temp_track_id", "number"])
                for key, digits in result.items():
                    writer.writerow([*key, digits])
            (args.out / "timings.json").write_text(json.dumps(times, indent=2))
            print(name, times[name], flush=True)


if __name__ == "__main__":
    main()
