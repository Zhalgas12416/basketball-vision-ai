"""Objectness loss / step-size ablations with full held-out replay."""

import argparse
import json

import cv2
import torch
from torch.nn import functional as F

from evaluation.ball_depth import ROOT, setup
from evaluation.ball_features import OUT, PIN, Probe, load_dataset, model
from evaluation.ball_fit import geometry, measure, summary


def objective(z, y, kind):
    loss = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    if kind == "focal":
        return (loss * (1 - (-loss).exp()).square()).mean()
    if kind == "balanced":
        return 0.5 * (loss[y.bool()].mean() + loss[~y.bool()].mean())
    if kind == "bce":
        return loss.mean()
    raise ValueError(kind)


def train():
    torch.set_num_threads(4)
    d = torch.load(OUT / "features.pt", weights_only=True)
    if d["pin"] != PIN or d["model"] != model.SHA256:
        raise ValueError("Stale features")
    raw = d["raw"]
    valid, iou = geometry(raw, d["boxes"])
    pos = iou >= 0.5
    use = valid & (pos | ((iou < 0.2) & (raw[..., 5] >= 0.25) & (raw[..., 4] >= 0.01)))
    weights = {}
    results = {}
    for kind in ("bce", "balanced", "focal"):
        for lr in (0.0003, 0.001, 0.003):
            name = f"{kind}-{lr}"
            layers = []
            results[name] = {}
            for group, game in enumerate((4, 1, 3)):
                held = d["groups"] == group
                n, s, k = (use & ~held[:, None, None]).nonzero(as_tuple=True)
                x = d["features"][n, 1, s, k]
                y = pos[n, s, k].float()
                w = d["weights"][1].clone().requires_grad_()
                opt = torch.optim.Adam([w], lr=lr)
                for _ in range(10):
                    logits = (x * w[s, :192]).sum(-1) + w[s, 192]
                    loss = objective(logits, y, kind)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                layers.append(w.detach())
                pred = raw[held].clone()
                values = (d["features"][held, 1] * w.detach()[None, :, None, :192]).sum(
                    -1
                ) + w.detach()[None, :, None, 192]
                pred[..., 4] = values.sigmoid()
                results[name][game] = {
                    str(t): measure(pred, valid[held], iou[held], d["boxes"][held], t)
                    for t in (0.35, 0.05)
                }
            weights[name] = torch.stack(layers)
            print(
                name,
                summary(
                    torch.tensor([r["0.35"] for r in results[name].values()])
                    .sum(0)
                    .tolist()
                ),
            )
    torch.save(weights, ROOT / "sweep.pt")
    (ROOT / "shortlist.json").write_text(json.dumps(results, indent=2))


@torch.no_grad()
def replay():
    setup()
    net = Probe().cuda().eval()
    weights = torch.load(ROOT / "sweep.pt", weights_only=True, map_location="cuda")
    layers = torch.stack(list(weights.values()))
    metrics = {
        key: {game: {str(t): [0, 0, 0] for t in (0.35, 0.05)} for game in (4, 1, 3)}
        for key in weights
    }
    for image, g, box in load_dataset():
        features = {}
        raw = net(
            torch.from_numpy(cv2.dnn.blobFromImage(image)).cuda(), features=features
        )
        parts = []
        for s in range(3):
            w = layers[:, g, s]
            features_s = features[f"head.obj_preds.{s}.weight"]
            parts.append(
                F.conv2d(features_s, w[:, :192, None, None], w[:, 192]).flatten(2)[0]
            )
        values = torch.cat(parts, 1).sigmoid().cpu()
        if not torch.isfinite(values).all():
            raise ValueError("Nonfinite score")
        pred = raw.cpu()[:, None]
        boxes = torch.tensor([box])
        valid, iou = geometry(pred, boxes)
        for name, v in zip(weights, values, strict=True):
            pred[0, 0, :, 4] = v
            for t in (0.35, 0.05):
                counts = metrics[name][(4, 1, 3)[g]][str(t)]
                for j, num in enumerate(measure(pred, valid, iou, boxes, t)):
                    counts[j] += num
    (ROOT / "sweep.json").write_text(json.dumps(metrics, indent=2))
    print(
        "Matches shortlist",
        json.loads(json.dumps(metrics))
        == json.loads((ROOT / "shortlist.json").read_text()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "replay"))
    (train if parser.parse_args().action == "train" else replay)()
