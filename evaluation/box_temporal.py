"""Diagnostic on adjacent raw frames, never substitute a predicted label."""

import json
from fractions import Fraction

import av
import cv2
import numpy as np

from adapters import basketball_yolox as model
from evaluation.box_proposals import ROOT, WORK, image, propose, rows


def main():
    data = rows()
    out = {}
    cv2.setNumThreads(3)
    net = cv2.dnn.readNetFromONNX(str(model.MODEL))
    for key in json.loads((WORK / "reference.json").read_text()):
        row = data[int(key)]
        path = ROOT / "studio" / row["session"]
        doc = json.loads((path / "annotations.json").read_text(encoding="utf8"))
        r = doc["labels"][str(int(row["sample"]) - 1)]
        c = doc["clips"][r["clip"]]
        ticks = c["source_pts"]
        j = r["clip_frame"]
        k = j - 1 if j else 1
        with av.open(str(path / c["file"])) as v:
            s = v.streams.video[0]
            t = round((ticks[k] - ticks[0]) * Fraction(*doc["time_base"]) / s.time_base)
            v.seek(t, stream=s)
            other = next(
                f.to_ndarray(format="bgr24") for f in v.decode(s) if f.pts == t
            )
        gray = cv2.cvtColor(image(row), cv2.COLOR_BGR2GRAY)
        pt = np.float32([[[r["u"], r["v"]]]])
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(
            gray, cv2.cvtColor(other, cv2.COLOR_BGR2GRAY), pt, None
        )
        out[key] = None
        if ok.item() and np.linalg.norm(nxt - pt) < 80:
            u, v = map(round, nxt.ravel())
            b = propose(other, dict(row, u=u, v=v), net).get("detector")
            if b:
                out[key] = (np.array(b) + np.tile((pt - nxt).ravel(), 2)).tolist()
    (WORK / "temporal.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
