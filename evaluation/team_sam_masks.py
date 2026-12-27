"""Development-only SAM mask ablation against identical YOLOX torso boxes.

Run extraction with .venv-sam and score with .venv. No network/model download.
All outputs (including masks) belong under ignored runs/.
"""
import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import csv
import json
import os
import sys

ROOT = Path("data/games_01")
OUT = Path("runs/team_sam_mask_02")
CHECKPOINT = Path("weights/sam3.1_multiplex.pt")


def load_subset():
    """Fixed sample: two calibration and two later frames per training game."""
    clips = defaultdict(dict)
    with (ROOT / "train_frames.csv").open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if float(row["timestamp_s"]) in (5.0, 15.0, 35.0, 95.0):
                clips[row["clip_id"]][int(row["frame_id"])] = (
                    float(row["timestamp_s"]),
                    ROOT / row["image"],
                    row["calibration"] == "1",
                )
    # Two predetermined development games, first and fourth in manifest.
    return dict(list(clips.items())[i] for i in (0, 3))


def extract_masks():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")

    def offline(event, args):
        if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
            raise RuntimeError("SAM benchmark must run offline")

    sys.addaudithook(offline)
    from PIL import Image
    from adapters.video import VideoFrame
    from adapters.sam3_local_adapter import checkpoint_digest, _sessions
    import torch
    from sam3.model_builder import build_sam3_predictor
    import gc

    entries = [(clip, fid, t, path) for clip, frames in load_subset().items()
               for fid, (t, path, _) in frames.items()]

    def frames():
        for index, (_, _, _, path) in enumerate(entries):
            with Image.open(path) as im:
                yield VideoFrame(index, float(index), im.convert("RGB"))

    OUT.mkdir(parents=True, exist_ok=True)
    # Stills have no temporal confirmation evidence. Explicitly disable
    # both video-only startup suppression mechanisms on this benchmark instance.
    # The default production adapter remains unchanged.
    cuda = torch.cuda
    cuda.reset_peak_memory_stats()
    start = perf_counter()
    checkpoint_hash = checkpoint_digest(CHECKPOINT)
    predictor = build_sam3_predictor(version="sam3.1", checkpoint_path=str(CHECKPOINT),
                                     use_fa3=False, compile=False, warm_up=False,
                                     async_loading_frames=False)
    model = predictor.model
    metrics = dict(frames=0, chunks=0, session_seconds={"player": 0.0},
                   device=cuda.get_device_name(), torch_version=str(torch.__version__),
                   checkpoint_sha256=checkpoint_hash, load_seconds=perf_counter()-start,
                   still_masklet_confirmation=False, still_hotstart_delay=0)
    try:
        model.masklet_confirmation_enable = False
        model.masklet_confirmation_consecutive_det_thresh = 1
        model.hotstart_delay = 0
        model.use_batched_grounding = False
        model.postprocess_batch_size = 1
        for frame, rows in _sessions(model, frames(), "development", {"player": "person"},
                                     1, None, metrics, torch, None):
            clip, fid, _, _ = entries[frame.frame_id]
            path = OUT / f"{clip}_{fid}.json"
            path.write_text(json.dumps([asdict(r) for r in rows]), encoding="utf-8")
            print(clip, fid, len(rows), flush=True)
    finally:
        metrics["peak_allocated_mib"] = cuda.max_memory_allocated()/2**20
        metrics["peak_reserved_mib"] = cuda.max_memory_reserved()/2**20
        outer, inner = model.tracker.bf16_context, predictor.bf16_context
        try:
            predictor.shutdown()
        finally:
            inner.__exit__(None, None, None)
            outer.__exit__(None, None, None)
        del predictor, model
        gc.collect()
        cuda.empty_cache()
    metrics.update(total_seconds=perf_counter() - start, source="sam3.1_native_person",
                   checkpoint=str(CHECKPOINT))
    (OUT / "inference.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(metrics, flush=True)


def score_masks():
    import numpy as np
    from PIL import Image
    from adapters.base_tracker import decode_mask
    from adapters.player_recovery import iou
    from adapters.player_motion import assignment
    from configs.team_classification import CANDIDATE
    from identification.team_prototypes import classify
    from identification.uniform_features import extract
    from identification.team_metrics import evaluate
    from scripts.team_data import load_rows, annotate, reference

    subset = load_subset()
    source = {clip: {fid: (t, Path("runs/team_cache_01") / clip / f"{fid}.png", cal)
                     for fid, (t, _, cal) in frames.items()}
              for clip, frames in subset.items()}
    key = ("adaptive", "hsv")
    start = perf_counter()
    rows, times = load_rows(source, [key])
    unmasked_seconds = times[key]
    by_frame = defaultdict(list)
    for row in rows:
        by_frame[row["clip_id"], row["frame_id"]].append(row)
    labels = {}
    for path in (ROOT / "annotations" / name for name in ("pair2.csv", "pair3.csv")):
        labels.update({k: v for k, v in reference(path).items()
                       if k[0] in subset and k[1] in subset[k[0]]})
    annotate(rows, labels)
    # Match to the frozen YOLOX box only. No labels or team inference enter mask association.
    masked_seconds = 0.
    masks_found = 0
    ious = []
    feature_count = 0
    for (clip, fid), group in by_frame.items():
        mask_path = OUT / f"{clip}_{fid}.json"
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing mask pass: {mask_path}")
        masks = json.loads(mask_path.read_text(encoding="utf-8"))
        costs = [[1 - iou(r["box"], m["bbox_xyxy"]) for m in masks] for r in group]
        pairs = dict(assignment(costs, .5))
        with Image.open(source[clip][fid][1]) as im:
            rgb = np.asarray(im.convert("RGB"))
        for i, row in enumerate(group):
            row["sam"] = None
            if i not in pairs:
                continue
            masks_found += 1
            ious.append(1 - costs[i][pairs[i]])
            tic = perf_counter()
            mask = decode_mask(masks[pairs[i]]["mask_rle"])
            row["sam"] = extract(rgb, row["box"], region="adaptive", space="hsv", mask=mask)
            masked_seconds += perf_counter() - tic
            feature_count += row["sam"] is not None

    compared = {}
    for policy in ("unmasked", "paired_unmasked", "strict_masked", "mask_or_unmasked"):
        result = []
        for clip in subset:
            selected = []
            for r in rows:
                if r["clip_id"] != clip:
                    continue
                vec = r["vectors"][key]
                if policy == "paired_unmasked" and r["sam"] is None:
                    vec = None
                elif policy == "strict_masked":
                    vec = r["sam"]
                elif policy == "mask_or_unmasked" and r["sam"] is not None:
                    vec = r["sam"]
                selected.append(dict(r, vectors={key: vec}))
            result += classify(selected, **CANDIDATE)
        samples = [r for r in result if not r["calibration"]]
        per_game = {clip: evaluate([r for r in samples if r["clip_id"] == clip])
                    for clip in subset}
        compared[policy] = {
            "aggregate": evaluate(samples),
            "per_game": per_game,
            "paired_crops": evaluate([r for r in samples if r["sam"] is not None]),
        }
    inference = json.loads((OUT / "inference.json").read_text(encoding="utf-8"))
    summary = dict(sampled_games=len(subset), sampled_images=sum(map(len, subset.values())),
                   frozen_yolox_boxes=len(rows), mask_match_count=masks_found,
                   mask_valid_features=feature_count,
                   mean_mask_bbox_iou=float(np.mean(ious)) if ious else None,
                   unmasked_feature_seconds=unmasked_seconds, masked_feature_seconds=masked_seconds,
                   replay_seconds=perf_counter() - start, results=compared, inference=inference)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name, method in compared.items():
        result = method["aggregate"]
        print(name, {k: result[k] for k in ("correct", "wrong", "accuracy", "coverage")},
              flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=("extract", "score"))
    args = cli.parse_args()
    (extract_masks if args.phase == "extract" else score_masks)()
