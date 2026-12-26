"""Fixed three-fold pilot. No evaluation-game access or production writes."""

import argparse
import json
import re
import time

import torch
from torch.nn import functional as F

from evaluation.ball_features import OUT, PIN, model


def geometry(raw, boxes):
    # [image, stride, candidate, 4] in native crop pixels.
    xy = raw[..., :2]
    wh = raw[..., 2:4]
    valid = ((xy >= 0) & (xy < 640) & (wh > 0) & (wh <= 640)).all(-1)
    lo = (xy - wh / 2).clamp(0, 640)
    hi = (xy + wh / 2).clamp(0, 640)
    gt = boxes[:, None, None, :2]
    size = boxes[:, None, None, 2:]
    overlap = (
        (torch.minimum(hi, gt + size) - torch.maximum(lo, gt)).clamp_min(0).prod(-1)
    )
    iou = overlap / ((hi - lo).prod(-1) + size.prod(-1) - overlap).clamp_min(1e-6)
    return valid, iou


def fit(features, initial, raw, valid, iou, train, head):
    # Each stride uses its own 192-channel classifier plus scalar bias.
    positive = iou >= 0.5
    negative = (iou < 0.2) & (raw[..., 5] >= 0.25) & (raw[..., 4] >= 0.01)
    keep = train[:, None, None] & valid & (positive | negative)
    n, s, k = keep.nonzero(as_tuple=True)
    x = features[n, head, s, k]
    y = positive[n, s, k].float()
    if not y.any() or y.all():
        raise ValueError("Need both classes")
    w = initial.clone().requires_grad_()
    opt = torch.optim.Adam([w], lr=0.001)
    losses = []
    for _ in range(10):
        logits = (x * w[s, :192]).sum(-1) + w[s, 192]
        loss = F.binary_cross_entropy_with_logits(logits, y)
        opt.zero_grad()
        loss.backward()
        if not torch.isfinite(w.grad).all():
            raise ValueError("Nonfinite gradient")
        opt.step()
        losses.append(float(loss.detach()))
    return w.detach(), {
        "loss": losses,
        "positives": int(y.sum()),
        "negatives": int(len(y) - y.sum()),
    }


def measure(raw, valid, iou, boxes, threshold):
    # One candidate per image, with the production class and geometry gates.
    score = raw[..., 4] * raw[..., 5]
    mask = valid & (raw[..., 5:].argmax(-1) == 0) & (score >= threshold)
    best, index = score.masked_fill(~mask, -1).flatten(1).max(1)
    matched = iou.flatten(1).gather(1, index[:, None]).squeeze(1)
    tp = int(((best >= 0) & (matched >= 0.5)).sum())
    return [tp, int((best >= 0).sum()) - tp, int((boxes[:, 2] > 0).sum()) - tp]


def summary(counts):
    tp, fp, fn = counts
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }


def run(name):
    if not re.fullmatch("[a-zA-Z0-9_-]+", name):
        raise ValueError("Invalid run name")
    torch.set_num_threads(4)
    torch.manual_seed(0)
    data = torch.load(OUT / "features.pt", map_location="cpu", weights_only=True)
    if data["pin"] != PIN or data["model"] != model.SHA256:
        raise ValueError("Stale cache")
    raw, boxes, groups = data["raw"], data["boxes"], data["groups"]
    if groups.bincount().tolist() != [493, 67, 70]:
        raise ValueError("Wrong folds")
    valid, iou = geometry(raw, boxes)
    folder = OUT / name
    folder.mkdir()
    results = {
        "pin": PIN,
        "model": model.SHA256,
        "extract": data["stats"],
        "folds": {},
        "pooled": {},
    }
    for mode in ("baseline", "class", "objectness"):
        pooled = {str(t): torch.zeros(3, dtype=torch.long) for t in (0.35, 0.05)}
        for group, game in enumerate((4, 1, 3)):
            held = groups == group
            pred = raw[held].clone()
            log = {}
            if mode != "baseline":
                head = int(mode == "objectness")
                start = time.perf_counter()
                w, log = fit(
                    data["features"],
                    data["weights"][head],
                    raw,
                    valid,
                    iou,
                    ~held,
                    head,
                )
                log["fit_seconds"] = time.perf_counter() - start
                torch.save(w, folder / f"{mode}-hold-{game}.pt")
                x = data["features"][held, head]
                pred[..., 5 - head] = (
                    (x * w[None, :, None, :192]).sum(-1) + w[None, :, None, 192]
                ).sigmoid()
            for key, total in pooled.items():
                counts = measure(pred, valid[held], iou[held], boxes[held], float(key))
                total += torch.tensor(counts)
                log[key] = summary(counts)
            results["folds"].setdefault(game, {})[mode] = log
            print(game, mode, log["0.35"], flush=True)
        results["pooled"][mode] = {k: summary(v.tolist()) for k, v in pooled.items()}
    (folder / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    print(results["pooled"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    run(parser.parse_args().name)
