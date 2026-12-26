"""Private, lossless RGB clips with source timestamps and blind ball labels."""

import hashlib
import json
import os
import random
import shutil
import tempfile
import time
from fractions import Fraction
from pathlib import Path

import av

HOME = Path(__file__).resolve().parents[1] / "runs" / "studio"


def windows(duration, count, seconds, seed):
    """Sort uniform offsets in the unused time, leaving one clip between offsets."""
    slack = duration - count * seconds
    if slack < 0 or count < 1 or seconds <= 0:
        raise ValueError("Choose fewer clips or a shorter clip length for this game.")
    rng = random.Random(seed)
    return [
        x + i * seconds
        for i, x in enumerate(sorted(rng.random() * slack for _ in range(count)))
    ]


def save(path, doc):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def cut(video, stream, origin, start, seconds, dest, stride, progress):
    tb = stream.time_base
    start_tick = origin + start / float(tb)
    video.seek(int(start_tick), stream=stream, backward=True)
    pts = []
    with av.open(str(dest), "w") as out:
        track = out.add_stream("libx264rgb", rate=stream.average_rate or Fraction(30))
        track.codec_context.width, track.codec_context.height = (
            stream.codec_context.width,
            stream.codec_context.height,
        )
        track.codec_context.pix_fmt = "rgb24"
        track.codec_context.options = {
            "crf": "0",
            "preset": "ultrafast",
            "threads": "3",
            "g": "12",
        }
        track.codec_context.time_base = tb
        for frame in video.decode(stream):
            if frame.pts is None or frame.time_base != tb:
                raise ValueError("Missing or inconsistent source timestamps.")
            if frame.pts < start_tick:
                continue
            if frame.pts >= start_tick + seconds / float(tb):
                break
            if pts and frame.pts <= pts[-1]:
                raise ValueError("Non-increasing video timestamps.")
            if (frame.width, frame.height) != (
                track.codec_context.width,
                track.codec_context.height,
            ):
                raise ValueError("Video resolution changed inside the clip.")
            pts.append(frame.pts)
            rgb = av.VideoFrame.from_image(frame.to_image())
            rgb.time_base, rgb.pts = tb, frame.pts - pts[0]
            for packet in track.encode(rgb):
                out.mux(packet)
            progress()
        for packet in track.encode():
            out.mux(packet)
    if not pts:
        raise ValueError(
            "A sampled interval contains no video. Try a different recording."
        )
    with av.open(str(dest)) as check:
        if check.streams.video[0].frames != len(pts):
            raise ValueError("Clip frame count mismatch.")
    return {
        "file": dest.name,
        "start_s": start,
        "source_pts": pts,
        "targets": list(range(0, len(pts), stride)),
    }


def prepare(
    source,
    count=5,
    seconds=3,
    stride=6,
    *,
    root=HOME,
    seed=None,
    notify=lambda msg: None,
):
    if not (1 <= count <= 100 and 1 <= seconds <= 60 and 1 <= stride <= 300):
        raise ValueError("Use 1-100 clips, 1-60 seconds and a frame step of 1-300.")
    seed = random.SystemRandom().getrandbits(52) if seed is None else seed
    source = Path(source).resolve(strict=True)
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=root))
    try:
        stamp = source.stat()
        notify("Identifying game")
        h = hashlib.sha256()
        with source.open("rb") as f:
            for chunk in iter(lambda: f.read(4 << 20), b""):
                h.update(chunk)
                notify(f"Identifying game   {f.tell() / stamp.st_size:.0%}")
        with av.open(str(source)) as video:
            s = video.streams.video[0]
            origin = s.start_time or 0
            tb = s.time_base
            duration = (
                float(s.duration * tb)
                if s.duration
                else (video.duration or 0) / av.time_base
            )
            starts = windows(duration, count, seconds, seed)
            clips = []
            for i, start in enumerate(starts):
                msg = f"Cutting clip {i + 1} of {count}   /   {start:.1f}s"
                notify(msg)
                clips.append(
                    cut(
                        video,
                        s,
                        origin,
                        start,
                        seconds,
                        folder / f"clip_{i + 1:03d}.mp4",
                        stride,
                        lambda msg=msg: notify(msg),
                    )
                )
            doc = {
                "schema": "basketball.ball.v1",
                "mode": "blind",
                "game": source.name,
                "sha256": h.hexdigest(),
                "width": s.codec_context.width,
                "height": s.codec_context.height,
                "time_base": [tb.numerator, tb.denominator],
                "origin_pts": origin,
                "seed": seed,
                "seconds": seconds,
                "stride": stride,
                "clips": clips,
                "labels": {},
            }
        if source.stat().st_mtime_ns != stamp.st_mtime_ns:
            raise ValueError("Recording changed while preparing clips.")
        path = folder / "annotations.json"
        save(path, doc)
        return path
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise


class Session:
    def __init__(self, path):
        self.path = Path(path)
        self.doc = d = json.loads(self.path.read_text(encoding="utf8"))
        if d["schema"] != "basketball.ball.v1":
            raise ValueError("Unsupported annotation format.")
        self.tasks = [(i, j) for i, c in enumerate(d["clips"]) for j in c["targets"]]
        self.history = []
        self.revision = self.path.stat().st_mtime_ns

    def first_open(self, after=-1):
        return next(
            (
                i % len(self.tasks)
                for i in range(after + 1, after + 1 + len(self.tasks))
                if str(i % len(self.tasks)) not in self.doc["labels"]
            ),
            None,
        )

    def update(self, index, value):
        if self.path.stat().st_mtime_ns != self.revision:
            raise ValueError("Session changed elsewhere. Reopen it before editing.")
        labels = self.doc["labels"].copy()
        old = labels.pop(str(index), None)
        if value is not None:
            labels[str(index)] = value
        save(self.path, dict(self.doc, labels=labels))
        self.doc["labels"] = labels
        self.revision = self.path.stat().st_mtime_ns
        return old

    def mark(self, index, state, u=None, v=None, diameter=None):
        d = self.doc
        if state in ("visible", "partial"):
            if (
                u is None
                or v is None
                or not (0 <= u < d["width"] and 0 <= v < d["height"])
            ):
                raise ValueError("Mark a point on the frame.")
            if diameter is not None and not 0 < diameter <= max(
                d["width"], d["height"]
            ):
                raise ValueError("Invalid diameter.")
        elif state not in ("occluded", "absent", "unresolved") or (u, v, diameter) != (
            None,
            None,
            None,
        ):
            raise ValueError("Invalid visibility label.")
        i, j = self.tasks[index]
        tick = d["clips"][i]["source_pts"][j]
        record = {
            "clip": i,
            "clip_frame": j,
            "source_pts": tick,
            "pts": float(tick * Fraction(*d["time_base"])),
            "state": state,
            "u": u,
            "v": v,
            "diameter": diameter,
        }
        self.history.append((index, self.update(index, record)))

    def undo(self):
        if self.history:
            index, old = self.history[-1]
            self.update(index, old)
            self.history.pop()
            return index
