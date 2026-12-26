"""Phase 4.2 matched one-epoch objectness fits on the pinned development games."""

import json
import time

import torch
from torch.nn import functional as F

from evaluation.ball_features import OUT, PIN, Probe, load_dataset, model
from evaluation.ball_fit import geometry, measure, summary

ROOT = OUT / "candidate_audit"
SIZES = (6400, 1600, 400)


def setup():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.8)


def head_logits(net, features):
    params = dict(zip(net.keys, net.params, strict=True))
    logits = []
    for s in range(3):
        key = f"head.obj_preds.{s}."
        logits.append(
            F.conv2d(
                features[key + "weight"], params[key + "weight"], params[key + "bias"]
            ).flatten()
        )
    return torch.cat(logits)


def run():
    setup()
    ROOT.mkdir(exist_ok=False)
    data = torch.load(OUT / "features.pt", map_location="cpu", weights_only=True)
    if data["pin"] != PIN or data["model"] != model.SHA256:
        raise ValueError("Stale features")
    groups = data["groups"]
    boxes = data["boxes"]
    net = Probe().cuda().eval()
    start = time.perf_counter()
    images = []
    preds = []
    for i, (image, group, box) in enumerate(load_dataset()):
        if group != int(groups[i]) or box != boxes[i].tolist():
            raise ValueError("Order changed")
        x = torch.from_numpy(image).permute(2, 0, 1).contiguous()[None]
        images.append(x)
        with torch.no_grad():
            preds.append(net(x.cuda().float())[0].cpu())
    raw = torch.stack(preds)
    del preds, net
    idx = torch.cat(
        [
            p[..., 4].argsort(descending=True, stable=True)[:, :64] + offset
            for p, offset in zip(raw.split(SIZES, 1), (0, 6400, 8000), strict=True)
        ],
        1,
    )
    selected = raw[torch.arange(len(raw))[:, None], idx]
    torch.testing.assert_close(
        selected, data["raw"].flatten(1, 2), rtol=1e-4, atol=2e-5
    )
    valid, iou = geometry(selected[:, None], boxes)
    pos = iou[:, 0] >= 0.5
    keep = valid[:, 0] & (
        pos
        | ((iou[:, 0] < 0.2) & (selected[..., 5] >= 0.25) & (selected[..., 4] >= 0.01))
    )
    targets = [
        (idx[i, mask].cuda(), pos[i, mask].float().cuda())
        for i, mask in enumerate(keep)
    ]
    torch.save(
        {
            "raw": raw,
            "groups": groups,
            "boxes": boxes,
            "pin": PIN,
            "model": model.SHA256,
        },
        ROOT / "baseline.pt",
    )
    print("Baseline", time.perf_counter() - start, flush=True)
    del data
    for group, game in enumerate((4, 1, 3)):
        ids = torch.where((groups != group) & keep.any(1))[0]
        order = ids[
            torch.randperm(len(ids), generator=torch.Generator().manual_seed(42))
        ]
        held = torch.where(groups == group)[0]
        for deep in (False, True):
            name = ("deep" if deep else "frozen") + str(game)
            net = Probe().cuda().eval()
            head = []
            body = []
            for key, w in zip(net.keys, net.params, strict=True):
                if key.startswith("head.obj_preds."):
                    head.append(w)
                else:
                    w.requires_grad_(deep)
                    if deep:
                        body.append(w)
            opt = torch.optim.Adam(
                [{"params": head, "lr": 0.001}, {"params": body, "lr": 0.000001}],
                foreach=False,
            )
            start = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            losses = []
            for batch in order.split(16):
                opt.zero_grad(set_to_none=True)
                n = sum(len(targets[i][0]) for i in batch.tolist())
                total = 0.0
                for i in batch.tolist():
                    features = {}
                    net(images[i].cuda().float(), features=features)
                    indices, y = targets[i]
                    z = head_logits(net, features)[indices]
                    loss = F.binary_cross_entropy_with_logits(z, y, reduction="sum") / n
                    loss.backward()
                    total += float(loss.detach())
                    del features, z, loss
                if not torch.isfinite(
                    torch.nn.utils.clip_grad_norm_(net.parameters(), float("inf"))
                ):
                    raise ValueError("Nonfinite gradient")
                opt.step()
                losses.append(total)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            with torch.no_grad():
                out = torch.cat(
                    [net(images[i].cuda().float()).cpu() for i in held.tolist()]
                )
            if not torch.isfinite(out).all():
                raise ValueError("Invalid output")
            v, j = geometry(out[:, None], boxes[held])
            stats = {
                str(t): summary(measure(out[:, None], v, j, boxes[held], t))
                for t in (0.35, 0.05)
            }
            stats.update(
                seconds=seconds,
                allocated=torch.cuda.max_memory_allocated() / 2**20,
                reserved=torch.cuda.max_memory_reserved() / 2**20,
                train_images=len(order),
                losses=losses,
                trained_parameters=sum(
                    p.numel() for p in net.parameters() if p.grad is not None
                ),
            )
            torch.save(
                {
                    k: p.detach().cpu()
                    for k, p in zip(net.keys, net.params, strict=True)
                    if p.grad is not None
                },
                ROOT / f"{name}.pt",
            )
            (ROOT / f"{name}.json").write_text(json.dumps(stats, allow_nan=False))
            print(name, stats["0.35"], seconds, stats["reserved"], flush=True)
            del net, opt, head, body, out, w
            torch.cuda.empty_cache()


if __name__ == "__main__":
    run()
