"""Fresh CUDA replay of all 8,400 candidates with each held-out head."""

import argparse
import json
import re
from collections import Counter

import cv2
import torch
from torch.nn import functional as F

from evaluation.ball_features import OUT, PIN, Probe, load_dataset, model
from evaluation.ball_fit import geometry


@torch.no_grad()
def replay(name):
    if not re.fullmatch("[a-zA-Z0-9_-]+", name):
        raise ValueError("Invalid name")
    folder = OUT / name
    metrics = json.loads((folder / "metrics.json").read_text())
    if metrics["pin"] != PIN or metrics["model"] != model.SHA256:
        raise ValueError("Invalid run")
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.8)
    net = Probe().cuda().eval()
    layers = {
        (g, h): torch.load(folder / f"{h}-hold-{g}.pt", weights_only=True).cuda()
        for g in (4, 1, 3)
        for h in ("class", "objectness")
    }
    counts = Counter()
    outcomes = []
    for im, group, box in load_dataset():
        game = (4, 1, 3)[group]
        feat = {}
        original = net(
            torch.from_numpy(cv2.dnn.blobFromImage(im)).cuda(), features=feat
        )
        valid, iou = geometry(original[:, None], torch.tensor([box], device="cuda"))
        row = {
            "game": game,
            "best_iou": float(iou[valid].max()),
            "positive": bool(box[2]),
        }
        for mode in ("baseline", "class", "objectness"):
            pred = original.clone()
            if mode != "baseline":
                col, key = (5, "cls") if mode == "class" else (4, "obj")
                output = []
                for s, w in enumerate(layers[game, mode]):
                    x = feat[f"head.{key}_preds.{s}.weight"]
                    output.append(
                        F.conv2d(x, w[:192].reshape(1, 192, 1, 1), w[192:]).flatten()
                    )
                pred[0, :, col] = torch.cat(output).sigmoid()
            raw = pred.cpu().numpy()
            for threshold in (0.35, 0.05):
                hit = model.decode(raw, (0, 0, 640, 640), (640, 640), threshold)
                overlap = 0
                if hit:
                    (a, b, c, d), _ = hit
                    x, y, w, h = box
                    inter = max(0, min(c, x + w) - max(a, x)) * max(
                        0, min(d, y + h) - max(b, y)
                    )
                    overlap = float(inter / ((c - a) * (d - b) + w * h - inter))
                status = "tp" if overlap >= 0.5 else "fp" if hit else "none"
                counts[game, mode, str(threshold), status] += 1
                row[f"{mode}_{threshold}"] = [status, overlap]
        outcomes.append(row)
    mismatch = []
    for g, modes in metrics["folds"].items():
        for mode, record in modes.items():
            for t in ("0.35", "0.05"):
                for k in ("tp", "fp"):
                    n = counts[int(g), mode, t, k]
                    if record[t][k] != n:
                        mismatch.append([g, mode, t, k, record[t][k], n])
    report = {
        "outcomes": outcomes,
        "differences": mismatch,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }
    with (folder / "replay.json").open("x") as f:
        json.dump(report, f)
    print(
        "Differences",
        mismatch,
        "reachable",
        sum(o["best_iou"] >= 0.5 for o in outcomes),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    replay(parser.parse_args().name)
