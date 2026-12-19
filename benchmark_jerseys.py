"""Paired offline jersey benchmark. Run from the project root."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from PIL import Image

from adapters.track_cache import read_tracks
from identification.jersey_ocr import (DEFAULT_PROMPT, load_smolvlm, load_templates,
                                       match_template, number, torso)
from identification.track_stitcher import segment, stitch

SHORT = "What number is printed on the middle player's shirt? Digits only. If unclear output ?."


def prepare(args, *, start=None, stop=None):
    summary = json.loads((args.reference / "summary.json").read_text())
    ref = json.loads((args.run / "calibration.json").read_text())["reference"]
    examples = load_templates(args.templates)
    seeds = {f for group in examples.values() for _, f, _ in group}
    if (summary["clip_id"] != ref["clip_id"] or summary["reader"] != "templates"
            or sorted(seeds) != summary["excluded_seed_frames"]):
        raise ValueError("Reference and templates must match the track run")
    tracks = {(r.frame_id, r.temp_track_id): r for r in read_tracks(args.run / "tracks.parquet")
              if r.label == "player"}
    parts, teams, crops, original = defaultdict(list), {}, {}, {}
    region = summary["region"]
    left, top, right, bottom = region
    current = None
    with (args.reference / "identities.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            fid, tid, part = int(row["frame_id"]), row["temp_track_id"], row["segment"]
            key = fid, tid
            if (start is not None and fid < start) or (stop is not None and fid >= stop):
                continue
            track = tracks[key]
            if float(row["timestamp_s"]) != track.timestamp_s:
                raise ValueError("Track timestamp mismatch")
            if part:
                parts[part].append(track)
                teams[part] = row["team"]
            if row["sampled"] != "True":
                continue
            if fid in seeds or key in crops or not part:
                raise ValueError("Invalid paired sample")
            if fid != current:
                with Image.open(args.native / f"f{fid}.png") as im:
                    if im.size != (right-left, bottom-top):
                        raise ValueError("Wrong native region")
                    image = im.convert("RGB")
                current = fid
            patch, height = torso(image, region, track, ref["image_size"])
            crops[key] = patch, height, examples[row["team"]]
            original[key] = row["number_read"] or None
    if not crops or (start is None and stop is None and len(crops) != summary["sampled"]):
        raise ValueError("Incomplete paired sample")
    return parts, teams, crops, original


def measure(args, crops, original):
    import torch
    gpu = torch.cuda
    result = {}
    args.out.mkdir(exist_ok=False, parents=True)

    def record(name, answers, start, **info):
        info.update(seconds=perf_counter()-start, samples=len(crops))
        info["ms_per_crop"] = 1000*info["seconds"]/len(crops)
        result[name] = info
        with (args.out / (name + ".csv")).open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["frame_id", "temp_track_id", "number"])
            for key, answer in zip(crops, answers, strict=True):
                writer.writerow([*key, answer])
        (args.out / "timings.json").write_text(json.dumps(result, indent=2))
        print(name, info, flush=True)

    match_template(*next(iter(crops.values())))
    start = perf_counter()
    baseline = [match_template(*c)[0] for c in crops.values()]
    if baseline != list(original.values()):
        raise ValueError("Template replay differs from original")
    record("template", baseline, start)
    diagnostics = {}
    gpu.reset_peak_memory_stats()
    start = perf_counter()
    reader = load_smolvlm(args.weights, diagnostics=diagnostics, single_tile=True)
    gpu.synchronize()
    diagnostics.update(load_s=perf_counter()-start, load_reserved_mib=gpu.max_memory_reserved()/2**20)
    result["model"] = diagnostics
    print(diagnostics, flush=True)
    native = [c[0] for c in crops.values()]
    half = [p.resize((p.width//2, p.height//2), Image.Resampling.LANCZOS) for p in native]
    for name, images, batch, prompt in [
            ("native2", native, 2, DEFAULT_PROMPT), ("short2", native, 2, SHORT),
            ("half2", half, 2, DEFAULT_PROMPT), ("native1", native, 1, DEFAULT_PROMPT)]:
        gpu.empty_cache()
        reader(images[:batch], instruction=prompt)
        gpu.synchronize()
        gpu.reset_peak_memory_stats()
        start = perf_counter()
        answers = []
        for i in range(0, len(images), batch):
            answers.extend(reader(images[i:i+batch], instruction=prompt))
        gpu.synchronize()
        record(name, answers, start, batch=batch, prompt=prompt,
               allocated_mib=gpu.max_memory_allocated()/2**20,
               reserved_mib=gpu.max_memory_reserved()/2**20)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "reference", "templates", "native", "weights", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--rescore", action="store_true")
    return parser.parse_args()


def parse(path, keys, *, truth=False):
    data = {}
    seen = set()
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = int(row["frame_id"]), row["temp_track_id"]
            digits = row["number"]
            if key not in keys or key in data or (digits and number(digits) != digits):
                raise ValueError("Invalid key or number")
            if truth:
                identity = (row["team"], digits)
                if (not digits or identity[0] not in ("A", "B")
                        or (key[0], identity) in seen):
                    raise ValueError("Expected unique team and number per frame")
                seen.add((key[0], identity))
                data[key] = identity
            else:
                data[key] = digits or None
    if not data or (not truth and data.keys() != keys):
        raise ValueError("Empty or incomplete results")
    return data


def switches(labels, mapping):
    """Compare consecutive labelled sightings, retaining unmatched temporary IDs."""
    previous = {}
    changes = 0
    for key in sorted(labels):
        player = labels[key]
        current = mapping.get(key, key[1])
        if player in previous and current != previous[player]:
            changes += 1
        previous[player] = current
    return changes


def score(parts, teams, predictions, labels):
    correct = sum(predictions[k] == d for k, (_, d) in labels.items())
    reads = sum(predictions[k] is not None for k in labels)
    results = dict(reads=reads, correct=correct, wrong=reads-correct,
                   accuracy=correct/len(labels), coverage=reads/len(labels),
                   precision=correct/reads if reads else None,
                   all_reads=sum(x is not None for x in predictions.values()), votes={})
    reserved = {r.temp_track_id for group in parts.values() for r in group}
    for minimum in (2, 3):
        fragments = []
        for part, group in parts.items():
            evidence = {r.frame_id: d for r in group
                        if (d := predictions.get((r.frame_id, r.temp_track_id)))}
            frag = segment(group, teams[part], evidence, minimum=minimum)
            if frag:
                fragments.append(frag)
        mapping, conflicts = stitch(fragments, reserved)
        assigned = labels.keys() & mapping.keys()
        wrong = sum(mapping[k].split("-")[0] != "#".join(labels[k]) for k in assigned)
        results["votes"][minimum] = dict(assigned=len(assigned), wrong=wrong,
                                         correct=len(assigned)-wrong,
                                         coverage=len(assigned)/len(labels),
                                         switches=switches(labels, mapping),
                                         withheld_fragments=conflicts)
    return results


def fallback(templates, vlm, crops):
    """Exploratory replay. Only accept VLM digits seen in this kit's templates."""
    return {k: value or (vlm[k] if vlm[k] in {n for n, _, _ in crops[k][2]} else None)
            for k, value in templates.items()}


def main():
    args = arguments()
    parts, teams, crops, original = prepare(args)
    if not args.rescore:
        measure(args, crops, original)
    if args.labels:
        labels = parse(args.labels, crops.keys(), truth=True)
        timings = json.loads((args.out / "timings.json").read_text())
        report = dict(samples=len(crops), labelled=len(labels), players=len(set(labels.values())),
                      raw_switches=switches(labels, {}), timings=timings, results={})
        for name in ("template", "native2", "short2", "half2", "native1"):
            pred = parse(args.out / (name+".csv"), crops.keys())
            if name == "template" and pred != original:
                raise ValueError("Saved predictions differ from the template reference")
            report["results"][name] = score(parts, teams, pred, labels)
            if name == "native2":
                combined = fallback(original, pred, crops)
                report["results"]["template_then_vlm"] = score(parts, teams, combined, labels)
        (args.out / "summary.json").write_text(json.dumps(report, indent=2))
        print(report["results"])


if __name__ == "__main__":
    main()
