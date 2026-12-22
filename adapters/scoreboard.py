"""Read a configured broadcast scoreboard as independent, native-frame evidence."""

import argparse
from collections import defaultdict
from collections.abc import Iterator
import json
from pathlib import Path

import cv2
import numpy as np

from adapters.video import iter_frames


def _glyphs(image, row):
    left, top, right, bottom = row["box"]
    if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
        raise ValueError("Scoreboard row must use native pixels inside the source frame")
    gray = np.asarray(image.crop((left, top, right, bottom)).convert("L"))
    threshold = row["threshold"]
    selected = gray < threshold if row["dark_ink"] else gray > threshold
    foreground = selected.astype("uint8")
    _, _, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
    min_w, max_w, min_h, max_h, min_area = row["components"]
    boxes = sorted((x, y, w, h) for x, y, w, h, area in stats[1:]
                   if min_w <= w <= max_w and min_h <= h <= max_h and area >= min_area)
    return [cv2.resize(foreground[y:y+h, x:x+w], (18, 26), interpolation=cv2.INTER_NEAREST).astype(bool)
            for x, y, w, h in boxes]


def _templates(video, rows, examples):
    templates = defaultdict(list)
    last = max(examples)
    seen = set()
    for frame in iter_frames(video, frame_ids=examples):
        seen.add(frame.frame_id)
        for team, row in rows.items():
            glyphs = _glyphs(frame.image, row)
            digits = str(examples[frame.frame_id][team])
            if len(glyphs) != len(digits):
                raise ValueError(f"Scoreboard exemplar has the wrong number of glyphs at frame {frame.frame_id}")
            for digit, glyph in zip(digits, glyphs, strict=True):
                templates[digit].append(glyph)
        if frame.frame_id == last:
            break
    if seen != examples.keys() or set(templates) != set("0123456789"):
        raise ValueError("Scoreboard source frames must cover all ten digits")
    return templates


def _read(image, rows, templates):
    scores = {}
    for team, row in rows.items():
        glyphs = _glyphs(image, row)
        if not row["digit_count"][0] <= len(glyphs) <= row["digit_count"][1]:
            return None
        digits = []
        for glyph in glyphs:
            ranked = sorted((min(float(np.mean(glyph != example)) for example in samples), digit)
                            for digit, samples in templates.items())
            error, digit = ranked[0]
            if error > .10 or ranked[1][0] - error < .035:
                return None
            digits.append(digit)
        scores[team] = int("".join(digits))
    return scores


def score_updates(readings) -> Iterator[dict]:
    """Confirm a change with three consecutive reads and a nearby baseline."""
    baseline = pending = None
    consecutive = 0
    for reading in readings:
        score = reading["score"]
        if score is None or (baseline is not None and score == baseline["score"]):
            if score is not None:
                baseline = reading
            pending = None
            continue
        if pending is None or score != pending["score"]:
            pending, consecutive = reading, 1
            continue
        consecutive += 1
        if consecutive != 3:
            continue
        if (baseline is not None and pending["timestamp_s"] - baseline["timestamp_s"] <= .85
                and reading["timestamp_s"] - pending["timestamp_s"] <= .85):
            delta = {team: score[team] - baseline["score"][team] for team in ("A", "B")}
            if min(delta.values()) == 0 and sum(delta.values()) in (1, 2, 3):
                team = max(delta, key=delta.get)
                yield dict(kind="scoreboard_increase", team=team, points=delta[team],
                           before=dict(baseline), after=dict(pending), stable_through=dict(reading),
                           frame_id=pending["frame_id"], timestamp_s=pending["timestamp_s"])
        baseline, pending = reading, None


def compile_profile(video, profile):
    """Extract reusable digit masks from native frame examples."""
    rows = profile["rows"]
    if set(rows) != {"A", "B"}:
        raise ValueError("Scoreboard profile must map exactly two rows to teams A and B")
    examples = {row["frame_id"]: row["score"] for row in profile["examples"]}
    if not examples or any(type(frame) is not int or frame < 0 or set(scores) != {"A", "B"}
                           or any(type(score) is not int or score < 0 for score in scores.values())
                           for frame, scores in examples.items()):
        raise ValueError("Scoreboard exemplars require native frame IDs and nonnegative team scores")
    templates = _templates(video, rows, examples)
    return dict(rows=rows, every=profile.get("every", 8),
                templates={digit: [mask.astype("uint8").tolist() for mask in masks]
                           for digit, masks in sorted(templates.items())})


def read_scoreboard(video, observed, profile):
    """Read score rows offline from local crop settings and digit templates."""
    if "templates" not in profile:
        profile = compile_profile(video, profile)
    rows = profile["rows"]
    if set(rows) != {"A", "B"}:
        raise ValueError("Scoreboard profile must map exactly two rows to teams A and B")
    step = profile.get("every", 8)
    if type(step) is not int or step < 1:
        raise ValueError("Scoreboard sampling stride must be a positive integer")
    templates = {digit: np.asarray(masks) for digit, masks in profile["templates"].items()}
    if set(templates) != set("0123456789") or any(
        masks.ndim != 3 or masks.shape[1:] != (26, 18) or not len(masks)
        or not np.isin(masks, (0, 1)).all() for masks in templates.values()
    ):
        raise ValueError("Scoreboard templates require a nonempty set of binary masks for each digit")
    targets = {row["frame_id"]: row["timestamp_s"] for row in observed if row["frame_id"] % step == 0}
    readings = []
    for frame in iter_frames(video, observed[0]["timestamp_s"], observed[-1]["timestamp_s"] + 1e-7,
                             frame_ids=targets):
        if abs(frame.timestamp_s - targets[frame.frame_id]) > 1e-6:
            raise ValueError("Scoreboard frame differs from the native analytics timeline")
        readings.append(dict(frame_id=frame.frame_id, timestamp_s=frame.timestamp_s,
                             score=_read(frame.image, rows, templates)))
    if len(readings) != len(targets):
        raise ValueError("Source video did not cover the scoreboard sample frames")
    return dict(readings=readings, updates=list(score_updates(readings)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compile reusable scoreboard templates from a local recording")
    for name in ("video", "profile", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    source = json.loads(args.profile.read_text(encoding="utf-8-sig"))
    compiled = compile_profile(args.video, source)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(compiled, file)
        file.write("\n")
