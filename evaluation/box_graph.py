"""Fixed-shape YOLOX-M graph probe. No optimizer or parameter updates."""

import csv
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
from torch import nn
from torch.nn import functional as F

from adapters import basketball_yolox as model
from adapters import yolox


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        model.verify_model()
        graph = onnx.load(str(model.MODEL)).graph
        self.ops = list(graph.node)
        self.params = nn.ParameterList(
            nn.Parameter(torch.tensor(onnx.numpy_helper.to_array(w)))
            for w in graph.initializer
        )
        self.keys = [w.name for w in graph.initializer]
        self.input = graph.input[0].name
        self.output = graph.output[0].name

    def forward(self, x, *, features=None):
        data = dict(zip(self.keys, self.params, strict=True))
        data[self.input] = x
        for node in self.ops:
            op = node.op_type
            a = {t.name: onnx.helper.get_attribute_value(t) for t in node.attribute}
            args = [data.get(k) for k in node.input]
            z = args[0] if args else None
            if op == "Constant":
                y = torch.tensor(onnx.numpy_helper.to_array(a["value"]))
                if y.is_floating_point():
                    y = y.to(x.device)
            elif op == "Conv":
                if features is not None and node.input[1].startswith(
                    ("head.cls_preds.", "head.obj_preds.")
                ):
                    features[node.input[1]] = z
                y = F.conv2d(*args, stride=a["strides"], padding=a["pads"][:2])
            elif op == "Sigmoid":
                y = z.sigmoid()
            elif op == "Mul":
                y = z * args[1]
            elif op == "Add":
                y = z + args[1]
            elif op == "MaxPool":
                y = F.max_pool2d(z, a["kernel_shape"], a["strides"], a["pads"][:2])
            elif op == "Resize":
                y = F.interpolate(
                    z, scale_factor=tuple(args[2].tolist()[2:]), mode="nearest"
                )
            elif op == "Slice":
                slices = [slice(None)] * z.ndim
                if len(args) == 4:
                    args.append(torch.ones_like(args[1]))
                for i, j, k, l in zip(*[b.tolist() for b in args[1:]], strict=True):
                    slices[k] = slice(i, j, l)
                y = z[tuple(slices)]
            elif op == "Concat":
                y = torch.cat(args, dim=a["axis"])
            elif op == "Unsqueeze":
                y = z.unsqueeze(a["axes"][0])
            elif op == "Reshape":
                y = z.reshape(args[1].tolist())
            elif op == "Shape":
                y = torch.tensor(list(z.shape))
            elif op == "Expand":
                y = z.expand(args[1].tolist())
            elif op == "Transpose":
                y = z.permute(a["perm"])
            elif op == "Cast":
                y = z.float().to(x.device)
            elif op == "Exp":
                y = z.exp()
            else:
                raise ValueError(op)
            data[node.output[0]] = y
        return data[self.output]


def probe():
    from PIL import Image

    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = Probe().to(device)
    print(device, sum(p.numel() for p in m.parameters()), flush=True)
    ref = cv2.dnn.readNetFromONNX(str(model.MODEL))
    alt = yolox._network()
    folder = Path("runs/studio_eval/arrays")
    with (folder / "labels.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["split"] == "dev" and r["state"] == "visible"
        ]
    for r in rows[::35]:
        u, v = int(r["u"]), int(r["v"])
        l, t = max(0, min(u - 320, 1280)), max(0, min(v - 320, 440))
        im = np.load(folder / r["clip"] / (r["frame"] + ".npy"))[
            t : t + 640, l : l + 640
        ]
        x = cv2.dnn.blobFromImage(im)
        ref.setInput(x)
        b = ref.forward()
        with torch.no_grad():
            start = time.perf_counter()
            y = m(torch.from_numpy(x).to(device)).cpu().numpy()
            dt = time.perf_counter() - start

        def center(box, u=u, l=l, v=v, t=t):
            if box is None:
                return None
            p = np.array(box).reshape(2, 2).mean(0)
            return np.linalg.norm(p - [u - l, v - t])

        def hit(a):
            d = model.decode(a, (0, 0, 640, 640), (640, 640), 0.05)
            return center(d[0]) if d else None

        start = time.perf_counter()
        other = next(
            (
                center(box)
                for label, box, _ in yolox._infer(
                    alt, Image.fromarray(im[:, :, ::-1]), 1, 0.05
                )
                if label == "basketball"
            ),
            None,
        )
        print(
            "errors",
            abs(y - b).max(),
            abs(y - b).mean(),
            abs(y[:, :, 4:] - b[:, :, 4:]).max(),
            hit(b),
            hit(y),
            other,
            dt,
            time.perf_counter() - start,
            flush=True,
        )
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    out = m(torch.from_numpy(x).to(device))
    out[:, :, 4:].mean().backward()
    print(
        "grad",
        sum(
            p.grad is not None and torch.isfinite(p.grad).all().item()
            for p in m.parameters()
        ),
        len(m.params),
        torch.cuda.max_memory_allocated() / 2**20,
        torch.cuda.max_memory_reserved() / 2**20,
    )


if __name__ == "__main__":
    probe()
