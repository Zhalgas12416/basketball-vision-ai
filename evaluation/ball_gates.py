"""Disjoint first-failure accounting and single-gate counterfactuals."""

import json

import torch

from evaluation.ball_depth import ROOT
from evaluation.ball_features import PIN, model
from evaluation.ball_fit import geometry, summary


def diagnose(raw, boxes, t):
    valid, iou = geometry(raw[:, None], boxes)
    valid = valid[:, 0]
    good = valid & (iou[:, 0] >= 0.5)
    obj = raw[..., 4]
    ball = raw[..., 5]
    cls = raw[..., 5:].argmax(-1) == 0
    score = obj * ball
    stages = [
        boxes[:, 2] > 0,
        good.any(1),
        (good & (obj >= t)).any(1),
        (good & (score >= t)).any(1),
        (good & (score >= t) & cls).any(1),
    ]

    def counts(value, mask):
        best, idx = value.masked_fill(~(mask & valid), -1).max(1)
        tp = int(((best >= t) & good.gather(1, idx[:, None]).flatten()).sum())
        return summary([tp, int((best >= t).sum()) - tp, int(stages[0].sum()) - tp])

    baseline = counts(score, cls)
    labels = ["geometry", "objectness", "ball_factor", "wrong_class", "ranking"]
    sizes = [int(x.sum()) for x in stages] + [baseline["tp"]]
    losses = {k: a - b for k, a, b in zip(labels, sizes[:-1], sizes[1:], strict=True)}
    values, indices = score.masked_fill(~(valid & cls), -1).topk(min(5, score.shape[1]))
    return {
        "losses": losses,
        "baseline": baseline,
        "no_class_gate": counts(score, torch.ones_like(cls)),
        "no_objectness": counts(ball, cls),
        "no_ball_factor": counts(obj, cls),
        "class_first": int((good.any(1) & ~(good & cls).any(1)).sum()),
        "eligible_top5": int((good.gather(1, indices) & (values >= t)).any(1).sum()),
    }


def main():
    torch.set_num_threads(4)
    data = torch.load(ROOT / "baseline.pt", weights_only=True)
    if data["pin"] != PIN or data["model"] != model.SHA256:
        raise ValueError("Stale baseline")
    report = {}
    for t in (0.35, 0.05):
        report[str(t)] = {}
        for i, game in enumerate((4, 1, 3, "all")):
            mask = data["groups"] == i if i < 3 else slice(None)
            report[str(t)][game] = diagnose(data["raw"][mask], data["boxes"][mask], t)
        print(t, report[str(t)]["all"])
    raw = data["raw"]
    valid, iou = geometry(raw[:, None], data["boxes"])
    mask = valid[:, 0] & (raw[..., 5:].argmax(-1) == 0)
    score, idx = (raw[..., 4] * raw[..., 5]).masked_fill(~mask, -1).max(1)
    good = iou[:, 0].gather(1, idx[:, None]).flatten() >= 0.5
    curve = {}
    for percent in range(1, 101):
        above = score >= percent / 100
        tp = int((above & good).sum())
        curve[percent] = summary(
            [tp, int(above.sum()) - tp, int((data["boxes"][:, 2] > 0).sum()) - tp]
        )
    report["baseline_percent"] = curve
    (ROOT / "audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
