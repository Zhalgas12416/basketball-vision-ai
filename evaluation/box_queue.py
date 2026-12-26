"""Score optional pilot references separately, then freeze a review queue."""

import json
from statistics import median

from evaluation.box_proposals import WORK, bounded, rows


def iou(p, q):
    if not p:
        return 0
    a, b, c, d = p
    x, y, z, w = q
    inter = max(0, min(c, z) - max(a, x)) * max(0, min(d, w) - max(b, y))
    return inter / ((c - a) * (d - b) + (z - x) * (w - y) - inter)


def choose(r, boxes):
    for method in ("detector", "circle", "radial", "edge"):
        if boxes.get(method):
            return method, boxes[method]
    x, y = int(r["u"]), int(r["v"])
    return "manual", bounded([x - 18, y - 18, x + 18, y + 18])


def main():
    items = [
        json.loads(line) for line in (WORK / "methods.jsonl").read_text().splitlines()
    ]
    if [item["row"] for item in items] != rows():
        raise ValueError("Incomplete or stale proposals")
    for item in items:
        item["method"], item["box"] = choose(item["row"], item["boxes"])
    if (WORK / "reference.json").exists():
        refs = json.loads((WORK / "reference.json").read_text())
        candidates = {
            k: {i: items[int(i)]["boxes"].get(k) for i in refs}
            for k in ["drag", "edge", "circle", "ellipse", "radial", "detector"]
        }
        candidates["queue"] = {i: items[int(i)]["box"] for i in refs}
        for k in ["temporal", "single", "sam"]:
            if (WORK / (k + ".json")).exists():
                candidates[k] = json.loads((WORK / (k + ".json")).read_text())
        for method, boxes in candidates.items():
            values = [iou(boxes.get(i), ref) for i, ref in refs.items()]
            print(
                method,
                sum(bool(boxes.get(i)) for i in refs),
                sum(v >= 0.5 for v in values),
                round(median(values), 3),
            )
    with (WORK / "queue.json").open("x") as f:
        json.dump(items, f, indent=2)


if __name__ == "__main__":
    main()
