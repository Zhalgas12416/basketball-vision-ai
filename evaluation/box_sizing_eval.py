"""Compare original and simulated suggestions against a frozen set of prior decisions."""

from statistics import mean

from evaluation.box_queue import iou
from evaluation.box_review import Decisions
from evaluation.box_sizing import estimate


def measure(items, reviews, indices, settings):
    values = []
    for i in indices:
        ref = reviews[str(i)]["xyxy"]
        if not ref:
            continue
        orig = items[i]["box"]
        pred = estimate(items, i, *settings) if settings else orig
        values.append((iou(pred, ref), pred != orig, orig == ref and pred != orig))
    return (
        round(mean(v[0] for v in values), 4),
        sum(v[0] >= 0.7 for v in values),
        sum(v[1] for v in values),
        sum(v[2] for v in values),
        len(values),
    )


if __name__ == "__main__":
    s = Decisions()
    for mode in ["near", "drag", "both"]:
        best = max(
            (
                measure(s.items, s.doc["reviews"], range(96), (ratio, scale, mode)),
                (ratio, scale, mode),
            )
            for ratio in [2, 2.25, 2.5, 2.75, 3]
            for scale in [0.55, 0.65, 0.75, 0.85]
        )
        print(mode, best)
    print("original", measure(s.items, s.doc["reviews"], range(96), None))
    for setting in [None, (2, 0.75, "drag"), (2, 0.75, "near"), (2, 0.75, "both")]:
        print(
            "held out",
            setting,
            measure(s.items, s.doc["reviews"], range(96, 137), setting),
        )
