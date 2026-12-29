"""TrackID3x3 indoor preregistration. In-memory contract only, no real collector."""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import math
import re

REVISION = "ea0e641ee248b54369ac248c907fe8eecd579c41"
CLIPS = {
    "ground_truth/Indoor/MOT/basket_S1T1_pre.txt": "00609789d2dd4fb02665c693ee1770f3ab8e09d5",
    "ground_truth/Indoor/MOT/basket_S2T1_pre.txt": "d7c08d5fe7067c3d3bf735c536bb84bef34d7758",
    "ground_truth/Indoor/MOT/basket_S3T1_pre.txt": "f776f992fd7be2d5226607d25ff398b1381976a4",
}
MODEL_SHA256 = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
PERSON = NMS = MATCH = 0.5


def check(ok, why):
    if not ok:
        raise ValueError(why)


@dataclass(frozen=True)
class Schema:
    frame_base: int
    pixel_base: int
    layout: str
    delimiter: str
    # Exact trailing field tuple -> reviewed meaning. No implicit MOT flags.
    meanings: dict


def verify_blob(clip, data):
    """Compare original Git bytes before any line-ending or encoding conversion."""
    check(clip in CLIPS and type(data) is bytes, "Unexpected source")
    header = f"blob {len(data)}\0".encode("ascii")
    check(hashlib.sha1(header + data).hexdigest() == CLIPS[clip], "Annotation pin mismatch")


def box(values):
    check(len(values) == 4 and all(type(v) in (int, float) and math.isfinite(v)
                                  for v in values), "Invalid coordinates")
    x, y, r, b = values
    check(0 <= x < r <= 1280 and 0 <= y < b <= 720, "Invalid native box")
    return tuple(values)


def parse(text, schema):
    """Convert explicitly described rows to zero-based frames and half-open xyxy."""
    s = schema
    check(all(type(v) is int and v in (0, 1) for v in (s.frame_base, s.pixel_base))
          and s.layout in ("xywh", "xyxy-exclusive", "xyxy-inclusive")
          and s.delimiter in (",", "\t", "space") and s.meanings
          and all(isinstance(k, tuple) for k in s.meanings)
          and len(set(map(len, s.meanings))) == 1
          and set(s.meanings.values()) <= {"player", "ignored", "unknown"}, "Explicit schema required")
    frames = {}
    for line in text.splitlines():
        parts = line.split() if s.delimiter == "space" else [v.strip() for v in line.split(s.delimiter)]
        check(len(parts) >= 6 and all(parts) and all(re.fullmatch("[0-9]+", v) for v in parts[:2]),
              "Malformed MOT row")
        i, track = int(parts[0])-s.frame_base, int(parts[1])
        status = s.meanings.get(tuple(parts[6:]))
        check(i >= 0 and status is not None, "Invalid frame or unmapped fields")
        check(all(re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", v)
                  for v in parts[2:6]), "Malformed numeric field")
        x, y, a, b = map(float, parts[2:6])
        x -= s.pixel_base
        y -= s.pixel_base
        if s.layout == "xywh":
            a, b = x+a, y+b
        else:
            adjustment = int(s.layout == "xyxy-inclusive") - s.pixel_base
            a, b = a+adjustment, b+adjustment
        rect = box((x, y, a, b))
        rows = frames.setdefault(i, {})
        check(track not in rows and all(rect != old[1] for old in rows.values()), "Duplicate ID or box")
        rows[track] = (status, rect)
    check(frames, "No annotated frames")
    return frames


def sample(frames):
    ids = sorted(frames)
    check(ids and all(type(i) is int and i >= 0 for i in ids), "Invalid frame IDs")
    # Nearest annotated rank on the endpoint-inclusive grid, integer arithmetic.
    if len(ids) <= 100:
        return tuple(ids)
    return tuple(ids[(j*(len(ids)-1)+49)//99] for j in range(100))


def freeze(truth, exhaustive):
    """Require an explicit external completeness attestation for each selected ID."""
    check(set(truth) == set(CLIPS), "Frozen clips required")
    selected = []
    for clip in CLIPS:
        for i in sample(truth[clip]):
            rows = truth[clip][i]
            check(exhaustive.get((clip, i)) is True and len(rows) == 6
                  and all(status == "player" for status, _ in rows.values()), "Incomplete truth")
            refs = tuple(box(rows[k][1]) for k in sorted(rows))
            check(len(set(refs)) == 6, "Duplicate reference")
            selected.append((clip, i, refs))
    return tuple(selected)


def score(truth, exhaustive, predictions):
    """Ordered post-NMS records (clip, native frame ID, [(xyxy, score), ...])."""
    from evaluation.team_statistics import match, ratio

    totals = {clip: Counter() for clip in CLIPS}
    pooled = Counter()
    for (clip, i, refs), (key, frame, detections) in zip(
            freeze(truth, exhaustive), predictions, strict=True):
        check(clip == key and type(frame) is int and i == frame, "Wrong clip/frame order")
        check(isinstance(detections, list), "Missing predictions")
        preds = []
        for rect, confidence in detections:
            check(type(confidence) in (float, int) and PERSON <= confidence <= 1,
                  "Invalid post-threshold score")
            preds.append({"box": box(rect)})
        counts = Counter(frames=1)
        for ref, pred, _ in match([{"box": r} for r in refs], preds, MATCH):
            counts["fp" if ref is None else "fn" if pred is None else "tp"] += 1
        totals[clip].update(counts)
        pooled.update(counts)

    def rates(c):
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        return dict(frames=c["frames"], tp=tp, fp=fp, fn=fn,
                    precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn))

    return {"per_clip": {k: rates(v) for k, v in totals.items()}, "pooled": rates(pooled)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["collect"])
    parser.parse_args(argv)
    parser.error("Real TrackID3x3 access disabled pending separate approval.")


if __name__ == "__main__":
    main()
