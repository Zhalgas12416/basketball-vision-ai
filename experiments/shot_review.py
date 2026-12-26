"""Offline rim-relative shot attempts from calibrated video. No scoring overlays or labels."""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow.parquet as pq


def blobs(im, rim):
    a, b, c, d = rim
    cx, cy, w = (a + c) / 2, (b + d) / 2, c - a
    if w < 12 or cx + 5 * w <= 0 or cy + 1.3 * w <= 0:
        return []
    left = max(0, int(cx - 5 * w))
    top = max(0, int(cy - 5 * w))
    roi = im[top : int(cy + 1.3 * w), left : int(cx + 5 * w)]
    if not roi.size:
        return []
    blue, green, red = cv2.split(roi)
    mask = (cv2.subtract(red, green) > 22) & (cv2.subtract(red, blue) > 8)
    mask = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    _, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    points = []
    for (_, _, dx, dy, area), (x, y) in zip(stats[1:], centres[1:], strict=True):
        if (
            0.20 * w <= min(dx, dy)
            and max(dx, dy) <= 0.93 * w
            and 0.055 * w * w <= area <= 0.48 * w * w
            and area >= 0.42 * dx * dy
        ):
            points.append([(left + x - cx) / w, (top + y - cy) / w, area / (w * w)])
    return points


def scan(video, camera):
    table = pq.read_table(camera)
    with video.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != table.schema.metadata[b"video_sha256"].decode()
        ):
            raise ValueError("Camera source mismatch")
    rows = table.to_pylist()
    data = []
    with av.open(str(video)) as src:
        stream = src.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        start = rows[0]["timestamp_s"]
        src.seek(int(start / stream.time_base), stream=stream)
        for frame in src.decode(stream):
            if frame.time < start - 1e-5:
                continue
            r = rows[len(data)]
            if abs(frame.time - r["timestamp_s"]) > 1e-5:
                raise ValueError("Timestamp mismatch")
            points = (
                blobs(frame.to_ndarray(format="bgr24"), r["rim"]) if r["rim"] else []
            )
            data.append([r["frame_id"], frame.time, r["anchor_id"], points])
            if len(data) == len(rows):
                return data
    raise ValueError("Incomplete video")


def moving(data):
    points = []
    for i, (fid, t, anchor, group) in enumerate(data):
        for x, y, size in group:
            if abs(x) > 4.8 or y > 0.9:
                continue
            repeats = sum(
                1
                for _, other, view, ps in data[max(0, i - 15) : i + 16]
                if view == anchor
                and abs(other - t) <= 0.5
                and any((a - x) ** 2 + (b - y) ** 2 < 0.14**2 for a, b, _ in ps)
            )
            if repeats < 10:
                points.append((fid, t, anchor, x, y))
    return points


def attempts(data, minimum=7):
    """Fit partial flights between a high observation and a near-rim descent."""
    pts = moving(data)
    candidates = []
    for j, (fid, t, view, x, y) in enumerate(pts):
        if abs(x) > 0.95 or not -1.2 <= y <= 0.55:
            continue
        for i in range(j - 1, -1, -1):
            _, start, anchor, u, v = pts[i]
            dt = t - start
            if dt > 0.85:
                break
            if (
                dt < 0.16
                or anchor != view
                or v > -0.9
                or y - v < 0.38
                or abs(x - u) > 11 * dt
            ):
                continue
            if y - v > 14 * dt:
                continue
            for g in (9.0, 16.0, 24.0):
                speed = (y - v) / dt + g * dt / 2
                if speed < 2 or speed > 16:
                    continue
                line = []
                for p in pts[i : j + 1]:
                    k, s, a, b, c = p
                    tau = s - t
                    error = np.hypot(
                        b - x - (x - u) * tau / dt,
                        c - y - speed * tau - 0.5 * g * tau * tau,
                    )
                    if a == view and error < 0.17 and (not line or k != line[-1][0]):
                        line.append(p)
                if any(
                    a not in (None, view)
                    for _, _, a, _ in data[
                        pts[i][0] - data[0][0] : fid - data[0][0] + 1
                    ]
                ):
                    continue
                if (
                    len(line) < minimum
                    or max(q[1] - p[1] for p, q in itertools.pairwise(line)) > 0.15
                ):
                    continue
                if (
                    abs(x) > 0.5
                    and abs(x) > abs(u)
                    and min(abs(p[3]) for p in line) > 0.3
                ):
                    continue
                candidates.append((len(line), y - v, line))
    kept = []
    for _, _, line in sorted(candidates, key=lambda z: z[0] + 3 * z[1], reverse=True):
        if all(abs(line[-1][1] - other[-1][1]) > 1.1 for other in kept):
            kept.append(line)
    return sorted(kept, key=lambda z: z[-1][1])


def clock(t):
    tenths = round(t * 10)
    return f"{tenths // 600:02d}:{tenths // 10 % 60:02d}.{tenths % 10}"


def events(lines):
    rows = []
    for n, line in enumerate(lines, 1):
        start, t, view, _, _ = line[0]
        end, finish, *_ = line[-1]
        rows.append(
            {
                "event_id": f"S{n:02d}",
                "event_type": "SHOT_ATTEMPT",
                "status": "REVIEW",
                "start_frame_id": start,
                "end_frame_id": end,
                "timestamp_s": t,
                "end_timestamp_s": finish,
                "time": clock(finish),
                "anchor": view,
                "support": len(line),
                "clip": f"shot_{n:02d}_{clock(finish).replace(':', '-')}.mp4",
                "evidence": [
                    {"frame_id": k, "timestamp_s": s, "x_rims": x, "y_rims": y}
                    for k, s, _, x, y in line
                ],
            }
        )
    return rows


def clips(video, rows, first, last):
    with av.open(str(video)) as src:
        st = src.streams.video[0]
        for event in rows:
            center = event["end_timestamp_s"]
            lo, hi = max(first, center - 2.5), min(last, center + 1.5)
            src.seek(int(lo / st.time_base), stream=st)
            yield (
                event,
                lo,
                hi,
                (frame for frame in src.decode(st) if frame.time >= lo - 1e-6),
            )


def render(video, out, rows, data):
    from fractions import Fraction

    for event, lo, hi, frames in clips(video, rows, data[0][1], data[-1][1]):
        event["clip_start_s"] = lo
        event["clip_end_s"] = hi
        count = 0
        with av.open(
            str(out / event["clip"]), "w", options={"movflags": "+faststart"}
        ) as dst:
            stream = dst.add_stream("libx264", rate=30)
            stream.codec_context.width, stream.codec_context.height = 1280, 720
            stream.codec_context.pix_fmt = "yuv420p"
            stream.codec_context.options = {"preset": "veryfast", "crf": "19"}
            stream.codec_context.thread_count = 4
            for frame in frames:
                if frame.time > hi + 1e-6:
                    break
                img = (
                    frame.reformat(width=1280, height=720, format="bgr24")
                    .to_ndarray()
                    .copy()
                )
                cv2.rectangle(img, (0, 0), (330, 43), (29, 23, 17), -1)
                cv2.putText(
                    img,
                    f"{event['event_id']}   {clock(frame.time)}   REVIEW",
                    (14, 29),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.74,
                    (233, 248, 255),
                    2,
                    cv2.LINE_AA,
                )
                f = av.VideoFrame.from_ndarray(img, format="bgr24")
                f.pts = round((frame.time - lo) * 90000)
                f.time_base = Fraction(1, 90000)
                for packet in stream.encode(f):
                    dst.mux(packet)
                count += 1
            for packet in stream.encode():
                dst.mux(packet)
        if not count:
            raise ValueError("Empty clip")
        event["clip_frames"] = count


def main():
    from time import perf_counter

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("video", "camera", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    start = perf_counter()
    cv2.setNumThreads(2)
    args.out.mkdir(parents=True, exist_ok=False)
    data = scan(args.video, args.camera)
    if any(b[0] != a[0] + 1 or b[1] <= a[1] for a, b in itertools.pairwise(data)):
        raise ValueError("Expected contiguous frames and increasing PTS")
    rows = events(attempts(data))
    scan_s = perf_counter() - start
    (args.out / "candidates.json").write_text(json.dumps(data))
    render(args.video, args.out, rows, data)
    (args.out / "events.json").write_text(json.dumps(rows, indent=2))
    fields = [
        "event_id",
        "time",
        "timestamp_s",
        "end_timestamp_s",
        "start_frame_id",
        "end_frame_id",
        "anchor",
        "support",
        "status",
        "clip",
        "clip_start_s",
        "clip_end_s",
    ]
    with (args.out / "attempts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    from visualization.shot_queue import page, portable

    (args.out / "review.html").write_text(page(rows), encoding="utf8")
    portable(args.out, rows)
    report = {
        "source_sha256": pq.read_schema(args.camera).metadata[b"video_sha256"].decode(),
        "camera_sha256": hashlib.sha256(args.camera.read_bytes()).hexdigest(),
        "first": data[0][0],
        "last": data[-1][0],
        "frames": len(data),
        "attempts": len(rows),
        "scan_s": scan_s,
        "seconds": perf_counter() - start,
        "clip_seconds": sum(e["clip_end_s"] - e["clip_start_s"] for e in rows),
    }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
