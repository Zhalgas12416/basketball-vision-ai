"""Private frozen-head training inputs for the reviewed ball-v2 pilot."""

import json
import time
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch

from evaluation.box_graph import Probe, model

DATA = Path("runs/datasets/ball-v2")
OUT = Path("runs/b3_fit")
PIN = "99ff1fd94ad28083be67ac8998ad33da185d62f8f44bac1efdf02017dfee4320"


def checked(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Stale input {path}")
    return raw


def load_dataset():
    manifest = json.loads(checked(DATA / "manifest.json", PIN))
    coco = json.loads(
        checked(DATA / "annotations/instances_train2017.json", manifest["coco_sha256"])
    )
    plan = manifest["split_plan"]
    groups = plan["development"]
    if len(set(groups)) != 3 or set(groups) & set(plan["test"]):
        raise ValueError("Invalid split")
    boxes = {a["image_id"]: a["bbox"] for a in coco["annotations"]}
    for img, item in zip(coco["images"], manifest["items"], strict=True):
        if img["id"] != item["row"] + 1:
            raise ValueError("Mismatched row")
        raw = checked(DATA / "train2017" / img["file_name"], item["sha256"])
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        yield im, groups.index(item["source"]), boxes.get(img["id"], [0] * 4)


@torch.no_grad()
def extract():
    OUT.mkdir(exist_ok=True)
    dest = OUT / "features.pt"
    if dest.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.8)
    net = Probe().cuda().eval()
    params = dict(zip(net.keys, net.params, strict=True))
    weights = []
    for head in ("cls", "obj"):
        layers = []
        for s in range(3):
            name = f"head.{head}_preds.{s}"
            layers.append(
                torch.cat(
                    [params[name + ".weight"][0].flatten(), params[name + ".bias"][:1]]
                )
            )
        weights.append(torch.stack(layers))
    weights = torch.stack(weights).cpu()
    records = []
    start = time.perf_counter()
    for i, (im, group, box) in enumerate(load_dataset()):
        features = {}
        raw = net(
            torch.from_numpy(cv2.dnn.blobFromImage(im)).cuda(), features=features
        )[0]
        if not torch.isfinite(raw).all():
            raise ValueError("Invalid detector output")
        # Freeze the top 64 objectness candidates per stride before any fit.
        selected = []
        inputs = []
        for s, part in enumerate(raw.split([6400, 1600, 400])):
            idx = part[:, 4].argsort(descending=True, stable=True)[:64]
            selected.append(part[idx])
            inputs.append(
                torch.stack(
                    [
                        features[f"head.{h}_preds.{s}.weight"][0].flatten(1).T[idx]
                        for h in ("cls", "obj")
                    ]
                )
            )
        chosen = torch.stack(selected).cpu()
        x = torch.stack(inputs, dim=1).cpu()
        restored = (x * weights[:, :, None, :192]).sum(-1) + weights[:, :, None, 192]
        torch.testing.assert_close(
            restored.sigmoid(),
            chosen[:, :, [5, 4]].permute(2, 0, 1),
            rtol=1e-4,
            atol=2e-5,
        )
        for threshold in (0.05, 0.35):
            full = model.decode(
                raw[None].cpu().numpy(), (0, 0, 640, 640), (640, 640), threshold
            )
            sparse = np.zeros((1, 8400, 15), np.float32)
            sparse[0, :192] = chosen.reshape(-1, 15).numpy()
            sub = model.decode(sparse, (0, 0, 640, 640), (640, 640), threshold)
            if (full is None) != (sub is None) or (
                full and not np.array_equal(full[0], sub[0])
            ):
                raise ValueError("Baseline decision lost")
        records.append((group, box, chosen, x))
        if i % 100 == 0:
            print(i, round(time.perf_counter() - start, 2), flush=True)
    groups, boxes, preds, inputs = zip(*records, strict=True)
    stats = {
        "seconds": time.perf_counter() - start,
        "allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "device": torch.cuda.get_device_name(),
    }
    result = {
        "pin": PIN,
        "model": model.SHA256,
        "groups": torch.tensor(groups),
        "boxes": torch.tensor(boxes),
        "raw": torch.stack(preds),
        "features": torch.stack(inputs),
        "weights": weights,
        "stats": stats,
    }
    tmp = dest.with_suffix(".tmp")
    torch.save(result, tmp)
    tmp.rename(dest)
    print(stats)


if __name__ == "__main__":
    extract()
