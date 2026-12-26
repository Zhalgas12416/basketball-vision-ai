"""Size proposals for offline human review only. No labels enter prediction."""

from math import sqrt
from statistics import median


def resize(box, factor):
    def fit(lo, hi, limit):
        width = hi - lo
        target = max(1, min(limit, round(width * factor)))
        if target == width and factor != 1:
            target = max(1, min(limit, width + (1 if factor > 1 else -1)))
        start = max(0, min(limit - target, (lo + hi - target) // 2))
        return start, start + target

    a, b, c, d = box
    left, right = fit(a, c, 1920)
    top, bottom = fit(b, d, 1080)
    return [left, top, right, bottom]


def nudge(box, dx, dy):
    a, b, c, d = box
    dx = max(-a, min(dx, 1920 - c))
    dy = max(-b, min(dy, 1080 - d))
    return [a + dx, b + dy, c + dx, d + dy]


def size(box):
    a, b, c, d = box
    return sqrt((c - a) * (d - b))


def estimate(items, i, ratio, drag_scale, mode):
    item = items[i]
    box = item["box"]
    row = item["row"]
    side = size(box)
    drag = float(row.get("diameter") or 0)
    near = []
    if mode != "drag":
        for j in range(max(0, i - 3), min(len(items), i + 4)):
            other = items[j]["row"]
            if (
                j != i
                and other["source"] == row["source"]
                and other["clip"] == row["clip"]
                and abs(float(other["pts"]) - float(row["pts"])) <= 1
            ):
                near.append(size(items[j]["box"]))
    target = side
    if mode != "near" and ratio * side <= drag <= min(5 * side, 180):
        target = drag * drag_scale
    if len(near) >= 2 and median(near) > side * 1.5:
        target = max(target, median(near))
    if target < side * 1.1:
        return box
    return resize(box, min(2.5, target / side))
