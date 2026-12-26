"""Validate blind Studio sessions and export the exact target frames to a private pilot dataset."""

import argparse
import csv
import hashlib
import json
import math
import re
from fractions import Fraction
from pathlib import Path

import av
import numpy as np


def checked_rows(doc):
    if (doc["schema"], doc["mode"], doc["width"], doc["height"]) != (
        "basketball.ball.v1",
        "blind",
        1920,
        1080,
    ):
        raise ValueError("Require a blind 1920x1080 Studio session")
    if not re.fullmatch("[0-9a-f]{64}", doc["sha256"]):
        raise ValueError("Invalid source hash")
    tb = Fraction(*doc["time_base"])
    if tb <= 0 or not doc["clips"] or doc["stride"] < 1:
        raise ValueError("Invalid timing or empty session")
    rows = []
    for i, c in enumerate(doc["clips"]):
        ticks = c["source_pts"]
        if (
            not ticks
            or any(type(t) is not int for t in ticks)
            or ticks != sorted(set(ticks))
            or c["targets"] != list(range(0, len(ticks), doc["stride"]))
        ):
            raise ValueError("Invalid clip timestamps or targets")
        for j in c["targets"]:
            r = doc["labels"].get(str(len(rows)))
            if not r:
                raise ValueError("Incomplete annotations")
            if (r["clip"], r["clip_frame"], r["source_pts"]) != (
                i,
                j,
                ticks[j],
            ) or not math.isclose(
                r["pts"], float(ticks[j] * tb), abs_tol=1e-8, rel_tol=0
            ):
                raise ValueError("Reference timestamp mismatch")
            u, v, diam = r["u"], r["v"], r["diameter"]
            if r["state"] in ("visible", "partial"):
                if (
                    u is None
                    or v is None
                    or not (0 <= u < 1920 and 0 <= v < 1080)
                    or (diam is not None and not 0 < diam <= 1920)
                ):
                    raise ValueError("Invalid point")
            elif r["state"] not in ("absent", "occluded", "unresolved") or (
                u,
                v,
                diam,
            ) != (None, None, None):
                raise ValueError("Invalid negative or unresolved annotation")
            rows.append(r)
    if len(doc["labels"]) != len(rows):
        raise ValueError("Unexpected extra labels")
    return rows


def plan(paths, split):
    jobs = []
    seen = set()
    games = {}
    for path in paths:
        raw = path.read_bytes()
        doc = json.loads(raw)
        source = doc["sha256"]
        group = split[source]
        if group not in ("dev", "validation", "test"):
            raise ValueError("Unknown split")
        game = games.setdefault(source, len(games))
        base = len(jobs)
        rows = [[] for c in doc["clips"]]
        for k, r in enumerate(checked_rows(doc)):
            i = r["clip"]
            rows[i].append(
                {
                    "clip": base + i,
                    "game": game,
                    "frame": r["clip_frame"],
                    "pts": r["pts"],
                    "action": "",
                    "state": r["state"],
                    "u": r["u"],
                    "v": r["v"],
                    "diameter": r["diameter"],
                    "uncertain": int(r["state"] == "unresolved"),
                    "split": group,
                    "source": source,
                    "source_pts": r["source_pts"],
                    "sample": k + 1,
                    "session": path.parent.name,
                }
            )
        for i, c in enumerate(doc["clips"]):
            file = path.parent / c["file"]
            if (
                file.resolve().parent != path.parent.resolve()
                or file.name != f"clip_{i + 1:03d}.mp4"
            ):
                raise ValueError("Invalid Studio clip path")
            for t in c["source_pts"]:
                key = (source, t * Fraction(*doc["time_base"]))
                if key in seen:
                    raise ValueError("Overlapping clips from the same recording")
                seen.add(key)
            jobs.append(
                (
                    file,
                    c,
                    Fraction(*doc["time_base"]),
                    rows[i],
                    hashlib.sha256(raw).hexdigest(),
                )
            )
    if not jobs or set(split) != set(games):
        raise ValueError("Expected all games in the split manifest")
    return jobs


def decode(file, clip, tb):
    ticks = clip["source_pts"]
    with av.open(str(file)) as video:
        s = video.streams.video[0]
        if (s.codec_context.width, s.codec_context.height, s.frames) != (
            1920,
            1080,
            len(ticks),
        ):
            raise ValueError("Clip metadata mismatch")
        s.codec_context.thread_count = 3
        for j in clip["targets"]:
            target = round((ticks[j] - ticks[0]) * tb / s.time_base)
            video.seek(target, stream=s)
            frame = next((f for f in video.decode(s) if f.pts >= target), None)
            if frame is None or frame.pts != target:
                raise ValueError(f"Target PTS not found in {file.name}")
            yield frame.to_ndarray(format="bgr24")


def export(jobs, out):
    out.mkdir(exist_ok=False, parents=True)
    with (out / "labels.csv.tmp").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(
            f, fieldnames=[*jobs[0][3][0], "annotation_sha256", "array_sha256"]
        )
        writer.writeheader()
        for i, (file, c, tb, rows, digest) in enumerate(jobs):
            folder = out / str(i)
            folder.mkdir()
            for row, image in zip(rows, decode(file, c, tb), strict=True):
                frame = folder / (str(row["frame"]) + ".npy")
                np.save(frame, image, allow_pickle=False)
                writer.writerow(
                    dict(
                        row,
                        annotation_sha256=digest,
                        array_sha256=hashlib.sha256(image).hexdigest(),
                    )
                )
            f.flush()
            print("Verified clip", i, len(rows), rows[0]["split"], flush=True)
    (out / "labels.csv.tmp").rename(out / "labels.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studio", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(
        plan(
            sorted(args.studio.glob("*/annotations.json")),
            json.loads(args.split.read_text()),
        ),
        args.out,
    )
