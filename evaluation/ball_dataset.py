"""Build a private COCO basketball pilot from frozen Studio frames and box reviews."""

import argparse
import csv
import json
import re
import tempfile
from collections import Counter
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from evaluation.box_proposals import BASE, ROOT, WORK
from evaluation.studio_frames import plan

SIDE = 640


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_bytes(
        json.dumps(data, sort_keys=True, indent=2, allow_nan=False).encode()
    )


def frozen_rows():
    with (BASE / "labels.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    sessions = dict.fromkeys(r["session"] for r in rows)
    require(all(re.fullmatch(r"[\w-]+", s) for s in sessions), "Invalid session")
    jobs = plan(
        [ROOT / "studio" / s / "annotations.json" for s in sessions],
        read(BASE.parent / "split.json"),
    )
    expected = (
        dict(r, annotation_sha256=h) for _, _, _, group, h in jobs for r in group
    )
    for r, orig in zip(rows, expected, strict=True):
        require(
            all(r[k] == ("" if v is None else str(v)) for k, v in orig.items()),
            "Frozen annotation drift",
        )
    return rows


def reviewed(rows, root=WORK):
    q = root / "queue.json"
    doc = read(root / "reviews.json")
    require(
        doc["schema"] == "ball.box.review.1" and doc["queue_sha256"] == digest(q),
        "Stale queue",
    )
    ids = [i for i, r in enumerate(rows) if r["split"] == "dev" and r["u"]]
    require(
        [item["row"] for item in read(q)] == [rows[i] for i in ids],
        "Changed review order",
    )
    records = doc["reviews"]
    require(set(records) == set(map(str, range(len(ids)))), "Incomplete review")
    result = {}
    for j, i in enumerate(ids):
        rec = records[str(j)]
        require(
            all(rec[k] == rows[i][k] for k in ("source", "source_pts")),
            "Review mismatch",
        )
        require(
            rec["decision"] in ("accepted", "uncertain", "rejected"), "Unknown decision"
        )
        result[i] = rec
    return result


def frame(r):
    a = np.load(
        BASE / str(int(r["clip"])) / (str(int(r["frame"])) + ".npy"), allow_pickle=False
    )
    require(
        a.dtype == np.uint8
        and a.shape == (1080, 1920, 3)
        and sha256(a).hexdigest() == r["array_sha256"],
        "Invalid native frame",
    )
    return a


def fingerprint(a):
    thumb = cv2.cvtColor(
        cv2.resize(a, (32, 18), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
    )
    g = cv2.resize(thumb, (9, 8), interpolation=cv2.INTER_AREA)
    return int.from_bytes(
        np.packbits(g[:, 1:] > g[:, :-1]).tobytes(), "big"
    ), thumb.astype(np.int16)


def duplicates(rows):
    seen = {}
    prints = []
    pairs = []
    for i, r in enumerate(rows):
        h = r["array_sha256"]
        code, thumb = fingerprint(frame(r))
        if h in seen:
            j = seen[h]
            require(rows[j]["split"] == r["split"], "Exact duplicate across partitions")
            pairs.append([j, i, "exact"])
        else:
            for j, (old, b) in enumerate(prints):
                if (old ^ code).bit_count() <= 4 and np.abs(thumb - b).mean() <= 2:
                    require(
                        rows[j]["split"] == r["split"],
                        "Inspect near duplicate across partitions",
                    )
                    pairs.append([j, i, "near"])
            seen[h] = i
        prints.append((code, thumb))
    return pairs


def origin(box, key):
    require(
        isinstance(box, list) and len(box) == 4 and all(type(x) is int for x in box),
        "Invalid box",
    )
    offsets = []
    for axis, limit in enumerate((1920, 1080)):
        a, b = box[axis], box[axis + 2]
        require(0 <= a < b <= limit and b - a <= SIDE, "Invalid extent")
        margin = min(24, a, limit - b, (SIDE - b + a) // 2)
        lo = max(0, b + margin - SIDE)
        hi = min(limit - SIDE, a - margin)
        n = int(sha256(f"ball-v1/{key}/{axis}".encode()).hexdigest(), 16)
        offsets.append(lo + n % (hi - lo + 1))
    return offsets


def select(r, review, negative):
    if r["split"] != "dev":
        return "held_out"
    if r["uncertain"] != "0":
        return "uncertain"
    if r["state"] == "absent":
        if not negative:
            return "unverified_absence"
        x, y = negative["xy"]
        require(
            type(x) is int
            and type(y) is int
            and 0 <= x <= 1280
            and 0 <= y <= 440
            and negative["reason"]
            and negative["reviewer"],
            "Invalid negative",
        )
        return x, y, None
    if r["state"] not in ("visible", "partial"):
        return r["state"]
    require(review is not None, "Missing review")
    if review["decision"] != "accepted":
        return review["decision"]
    box = review["xyxy"]
    x, y = origin(box, r["array_sha256"])
    return x, y, box


def export(dest, rows, reviews, pairs):
    audit = read(WORK / "crop_review.json")
    ns = audit["negatives"]
    quarantine = set(audit["quarantine"])
    negatives = {n["array_sha256"]: n for n in ns}
    require(len(ns) == len(negatives), "Repeated negative")
    skip = {i for _, i, kind in pairs if kind == "exact"}
    images = []
    labels = []
    items = []
    exclusions = {}
    stats = Counter()
    (dest / "train2017").mkdir()
    for i, r in enumerate(rows):
        neg = negatives.get(r["array_sha256"])
        choice = select(r, reviews.get(i), neg)
        if i in skip or isinstance(choice, str):
            exclusions[i] = "exact_duplicate" if i in skip else choice
            continue
        if r["array_sha256"] in quarantine:
            quarantine.remove(r["array_sha256"])
            exclusions[i] = "possible_secondary_ball_or_ambiguous"
            continue
        x, y, box = choice
        idx = i + 1
        name = f"{idx:06d}.png"
        path = dest / "train2017" / name
        patch = frame(r)[y : y + SIDE, x : x + SIDE]
        require(
            cv2.imwrite(str(path), patch, [cv2.IMWRITE_PNG_COMPRESSION, 1]),
            "PNG write failed",
        )
        images.append({"id": idx, "file_name": name, "width": SIDE, "height": SIDE})
        items.append(
            {
                "row": i,
                "source": r["source"],
                "source_pts": r["source_pts"],
                "array_sha256": r["array_sha256"],
                "xy": [x, y],
                "sha256": digest(path),
                "state": r["state"],
                "negative": neg,
            }
        )
        stats[f"game_{r['game']}_{r['state']}"] += 1
        if box:
            a, b, c, d = box
            w, h = c - a, d - b
            labels.append(
                {
                    "image_id": idx,
                    "id": idx,
                    "category_id": 1,
                    "bbox": [a - x, b - y, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
            stats["six_tile_full"] += int(
                any(
                    l <= a and c <= l + SIDE and t <= b and d <= t + SIDE
                    for l in (0, 640, 1280)
                    for t in (0, 440)
                )
            )
            for mode, l, t in [
                ("offset", x, y),
                (
                    "centred",
                    max(0, min(1280, (a + c) // 2 - 320)),
                    max(0, min(440, (b + d) // 2 - 320)),
                ),
            ]:
                stats[mode + "_central_half"] += int(
                    160 <= (a + c) / 2 - l < 480 and 160 <= (b + d) / 2 - t < 480
                )
            if not (a <= int(r["u"]) < c and b <= int(r["v"]) < d):
                stats["click_outside"] += 1
        else:
            negatives.pop(r["array_sha256"])
    require(
        labels and not negatives and not quarantine,
        "Empty dataset or unused crop review",
    )
    (dest / "annotations").mkdir()
    coco = dest / "annotations/instances_train2017.json"
    write(
        coco,
        {
            "images": images,
            "annotations": labels,
            "categories": [{"id": 1, "name": "basketball"}],
        },
    )
    sources = [
        BASE / "labels.csv",
        BASE.parent / "split.json",
        WORK / "queue.json",
        WORK / "reviews.json",
        WORK / "crop_review.json",
        Path(__file__),
    ]
    write(
        dest / "manifest.json",
        {
            "schema": "basketball.coco.1",
            "inputs": {p.name: digest(p) for p in sources},
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "coco_sha256": digest(coco),
            "items": items,
            "stats": stats,
            "excluded": exclusions,
            "duplicate_pairs": pairs,
        },
    )


def verify(dest, rows, reviews):
    m = read(dest / "manifest.json")
    coco = dest / "annotations/instances_train2017.json"
    require(digest(coco) == m["coco_sha256"], "COCO hash mismatch")
    data = read(coco)
    boxes = {a["image_id"]: a["bbox"] for a in data["annotations"]}
    require(len(boxes) == len(data["annotations"]), "Duplicate annotation")
    seen = set()
    for meta, img in zip(m["items"], data["images"], strict=True):
        i = meta["row"]
        r = rows[i]
        require(
            i not in seen and img["id"] == i + 1 and r["split"] == "dev",
            "Invalid image reference",
        )
        seen.add(i)
        path = dest / "train2017" / img["file_name"]
        x, y = meta["xy"]
        patch = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        require(
            digest(path) == meta["sha256"]
            and patch.shape == (640, 640, 3)
            and np.array_equal(patch, frame(r)[y : y + 640, x : x + 640]),
            "Changed pixels",
        )
        if r["state"] == "absent":
            require(
                meta["negative"]["array_sha256"] == r["array_sha256"]
                and meta["negative"]["xy"] == [x, y],
                "Invalid negative evidence",
            )
            continue
        a, b, w, h = boxes.pop(i + 1)
        require(
            0 <= a < a + w <= 640
            and 0 <= b < b + h <= 640
            and reviews[i]["decision"] == "accepted"
            and [x + a, y + b, x + a + w, y + b + h] == reviews[i]["xyxy"],
            "Box mismatch",
        )
    require(
        not boxes and set(range(len(rows))) - seen == set(map(int, m["excluded"])),
        "Unaccounted records",
    )
    print(
        len(seen),
        "crops",
        len(data["annotations"]),
        "boxes",
        m["stats"],
        Counter(m["excluded"].values()),
        Counter(t for _, _, t in m["duplicate_pairs"]),
        digest(dest / "manifest.json"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    args = parser.parse_args()
    require(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", args.version), "Invalid version")
    dest = ROOT / "datasets" / args.version
    require(not dest.exists(), "Version exists")
    rows = frozen_rows()
    reviews = reviewed(rows)
    pairs = duplicates(rows)
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "export"
        stage.mkdir()
        export(stage, rows, reviews, pairs)
        verify(stage, rows, reviews)
        stage.rename(dest)


if __name__ == "__main__":
    main()
