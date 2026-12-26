"""Replay an earlier development recording with the historical fixed specialist crop."""

import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import av
import numpy as np
import torch

from evaluation.ball_depth import ROOT, setup
from evaluation.ball_features import DATA, PIN, Probe, model

VIDEO = Path("data/raw_clips/training recording 2.mov")
DEST = Path("runs/impact_cuda")
ROI = (1130, 252, 1770, 892)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def crops():
    x, y, r, b = ROI
    with av.open(str(VIDEO)) as src:
        for i, frame in enumerate(src.decode(video=0)):
            if i < 416:
                continue
            if i > 1015:
                break
            im = frame.to_ndarray(format="bgr24")[y:b, x:r]
            yield (
                i,
                frame.time,
                torch.from_numpy(np.ascontiguousarray(im))
                .permute(2, 0, 1)
                .contiguous()[None],
            )


@torch.no_grad()
def run():
    manifest = DATA / "manifest.json"
    source = sha(VIDEO)
    if (
        sha(manifest) != PIN
        or source != "79fc2170b54e664f446ae170e75b9956c1165889560848731a1bbed8ebd528dd"
    ):
        raise ValueError("Unexpected data")
    plan = json.loads(manifest.read_bytes())["split_plan"]
    if source in plan["development"] + plan["test"]:
        raise ValueError("Overlapping source")
    setup()
    DEST.mkdir(exist_ok=True)
    frames = list(crops())
    if len(frames) != 600 or any(
        abs(t - (7 + (i - 416) / 60)) > 1e-6 for i, t, _ in frames
    ):
        raise ValueError("Unexpected timeline")
    for mode in ("original", "frozen", "deep"):
        metadata = {"source": source, "roi": ROI, "base": model.SHA256, "mode": mode}
        net = Probe().eval()
        if mode != "original":
            path = ROOT / (mode + "1.pt")
            state = torch.load(path, map_location="cpu", weights_only=True)
            params = dict(zip(net.keys, net.params, strict=True))
            if (
                sum(w.numel() for w in state.values())
                != {"frozen": 579, "deep": 23264403}[mode]
            ):
                raise ValueError("Wrong checkpoint")
            for key, w in state.items():
                params[key].copy_(w)
            metadata["checkpoint"] = sha(path)
        torch.cuda.reset_peak_memory_stats()
        net.cuda()
        torch.cuda.synchronize()
        start = perf_counter()
        rows = []
        for i, t, x in frames:
            raw = net(x.cuda().float()).cpu().numpy()
            hit = model.decode(raw, ROI, (640, 640), 0.01)
            rows.append([i, t, *([*hit[0], hit[1]] if hit else [None] * 5)])
        metadata.update(
            seconds=perf_counter() - start,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        )
        del net
        if mode != "original":
            del params, state
        torch.cuda.empty_cache()
        temp = DEST / (mode + ".tmp")
        with temp.open("w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["frame_id", "timestamp_s", "x1", "y1", "x2", "y2", "score"])
            out.writerows(rows)
        metadata["csv_sha256"] = sha(temp)
        (DEST / (mode + ".json")).write_text(json.dumps(metadata, indent=2))
        temp.replace(DEST / (mode + ".csv"))
        print(mode, metadata, flush=True)


if __name__ == "__main__":
    run()
