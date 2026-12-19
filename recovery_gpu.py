"""Run exactly one local inference pass per process with networking disconnected."""
import argparse
from collections import defaultdict
from contextlib import closing
import csv
from itertools import batched, islice
import json
from math import isclose
import os
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq

from adapters.base_tracker import Observation
from adapters.sam3_local_adapter import track_sam
from adapters.track_cache import write_tracks
from adapters.video import iter_frames
from identification.jersey_ocr import load_smolvlm, torso


def interval(args):
    with closing(iter_frames(args.video)) as source:
        frames = islice(source, args.start, args.end+1)
        for i, frame in zip(range(args.start, args.end+1), frames, strict=True):
            if i != frame.frame_id:
                raise ValueError("Non-contiguous video indices")
            yield frame


def run_sam(args, metrics):
    boxes = {}

    def observations():
        with closing(interval(args)) as frames, closing(track_sam(
                frames, args.clip, args.checkpoint, prompt=args.prompt,
                targets=("player",), chunk_size=args.chunk, metrics=metrics)) as stream:
            for i, (frame, people) in zip(range(args.start, args.end+1), stream, strict=True):
                if frame.frame_id != i:
                    raise ValueError("Misaligned SAM frame")
                boxes[i] = []
                for p in people:
                    if p.label != "player" or p.frame_id != i or p.clip_id != args.clip:
                        raise ValueError("Unexpected SAM observation")
                    boxes[i].append([*p.bbox_xyxy, float(p.confidence)])
                    yield p

    if args.masks:
        count = write_tracks(args.out/"masks.parquet", observations())
    else:
        count = sum(1 for _ in observations())
    metrics.update(people=count, chunk_size=args.chunk, prompt=args.prompt)
    (args.out/"sam.json").write_text(json.dumps(boxes, allow_nan=False))


def crops(args):
    grouped = defaultdict(dict)
    for row in pq.read_table(args.tracks).to_pylist():
        i, pid = row["frame_id"], row["temp_track_id"]
        if not args.start <= i <= args.end:
            continue
        if row.get("clip_id", args.clip) != args.clip or not pid or pid in grouped[i]:
            raise ValueError("Invalid clip or duplicate player")
        grouped[i][pid] = row
    if not grouped:
        raise ValueError("No tracks in requested interval")
    for frame in interval(args):
        width, height = frame.image.size
        for pid, row in grouped[frame.frame_id].items():
            if not isclose(row["timestamp_s"], frame.timestamp_s, abs_tol=1e-6, rel_tol=0):
                raise ValueError("Player timestamp differs from source")
            if row["provenance"] == "PREDICTED":
                continue
            box = [row[k] for k in ("x1", "y1", "x2", "y2")]
            player = Observation(args.clip, frame.frame_id, frame.timestamp_s, "player",
                                 box, "manual", temp_track_id=pid)
            patch = torso(frame.image, (0, 0, width, height), player, frame.image.size)
            yield frame.frame_id, pid, patch[0] if patch else None


def run_vlm(args, metrics):
    read = load_smolvlm(args.model, diagnostics=metrics)
    results = []
    calls = inputs = 0
    for batch in batched(crops(args), args.batch):
        patches = [image for _, _, image in batch if image is not None]
        numbers = read(patches) if patches else []
        if len(numbers) != len(patches):
            raise ValueError("Expected one answer per submitted crop")
        calls += bool(patches)
        inputs += len(patches)
        answers = iter(numbers)
        for i, pid, image in batch:
            results.append((i, pid, next(answers) if image is not None else None))
    with (args.out/"vlm.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("frame_id", "temp_track_id", "number"))
        writer.writerows(results)
    metrics.update(batch=args.batch, calls=calls, inputs=inputs,
                   reads=sum(n is not None for _, _, n in results))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="pass_name", required=True)
    sam, vlm = sub.add_parser("sam"), sub.add_parser("vlm")
    for p in (sam, vlm):
        p.add_argument("--video", type=Path, required=True)
        p.add_argument("--clip", required=True)
        p.add_argument("--start", type=int, required=True)
        p.add_argument("--end", type=int, required=True, help="Inclusive frame index")
        p.add_argument("--out", type=Path, required=True)
    sam.add_argument("--checkpoint", type=Path, default=Path("weights/sam3.1_multiplex.pt"))
    sam.add_argument("--prompt", default="person")
    sam.add_argument("--chunk", type=int, default=4)
    sam.add_argument("--masks", action="store_true")
    vlm.add_argument("--model", type=Path, default=Path("weights/SmolVLM2"))
    vlm.add_argument("--tracks", type=Path, required=True)
    vlm.add_argument("--batch", type=int, default=2)
    args = parser.parse_args()
    if not 0 <= args.start <= args.end or min(getattr(args, "chunk", 1),
                                               getattr(args, "batch", 1)) < 1:
        parser.error("Invalid interval or batch size")
    return args


def main(args):
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TRANSFORMERS_OFFLINE="1", DO_NOT_TRACK="1")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(.95, 7.5*2**30/total), 0)
    torch.cuda.reset_peak_memory_stats()
    args.out.mkdir(parents=True, exist_ok=False)
    metrics = dict(clip=args.clip, first=args.start, last=args.end, mode=args.pass_name)
    start = perf_counter()
    if args.pass_name == "sam":
        run_sam(args, metrics)
    else:
        run_vlm(args, metrics)
    torch.cuda.synchronize()
    metrics.update(seconds=perf_counter()-start,
                   peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    (args.out/"metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print(metrics)


if __name__ == "__main__":
    main(arguments())
