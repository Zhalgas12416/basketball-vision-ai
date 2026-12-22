"""Render the source interval, with one annotated frame per tracking row."""

from collections import defaultdict, deque
from fractions import Fraction
from math import atan2, degrees, dist, isclose

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


INK, PAPER, MUTED, GRID = "#102231", "#F2F8FA", "#B0C5CE", "#375464"
RAW, TRACK, LIMIT = "#FFAE56", "#47EDD3", "#D1AAFF"
TEAMS = {"A": "#7DC3FF", "B": "#FF91AD"}
CLOCK = Fraction(1, 90000)


def _ellipse(ball):
    """Gaussian 95% contour, in native image pixels, largest radius first."""
    uu, uv, vv = (ball[k] for k in ("cov_uu", "cov_uv", "cov_vv"))
    if None in (uu, uv, vv):
        return None
    values, vectors = np.linalg.eigh([[uu, uv], [uv, vv]])
    if values[0] <= 0:
        return None
    minor, major = np.sqrt(-2 * np.log(0.05) * values)
    return major, minor, degrees(atan2(vectors[1, 1], vectors[0, 1]))


def _point(row, x, y):
    return None if row[x] is None or row[y] is None else (row[x], row[y])


def _panel(frame, players, ball, ref, ellipse):
    panel = Image.new("RGB", (480, 900), INK)
    draw = ImageDraw.Draw(panel)

    def label(x, y, text, color=PAPER, size=20, anchor="lm"):
        draw.text((x, y), str(text), fill=color, font=ImageFont.load_default(size=size), anchor=anchor)

    label(28, 36, "TRACKING REVIEW", TRACK)
    label(452, 36, f"Frame {frame['frame_id']}", MUTED, anchor="rm")
    label(28, 87, f"{frame['timestamp_s']:.3f} s", size=40)
    label(28, 146, "Possession", MUTED)
    label(452, 146, f"{frame['state']}   {frame['controller'] or '-'}", anchor="rm")
    if frame.get("possession_status"):
        label(28, 174, frame["possession_status"].replace("_", " ").title(), TRACK, 14)
    draw.line((28, 184, 452, 184), GRID)
    label(28, 217, "BALL   /   SOURCE PIXELS", MUTED, 17)
    for i, (name, xy, color) in enumerate((
            ("Raw  +", _point(ball, "raw_u", "raw_v"), RAW),
            ("Reconstructed", _point(ball, "u", "v"), TRACK))):
        label(28, 254 + i * 36, name, color)
        value = "Missing" if xy is None else f"{xy[0]:.1f},  {xy[1]:.1f}"
        label(452, 254 + i * 36, value, anchor="rm")
    label(28, 328, ball["provenance"] or "Unknown", TRACK)
    label(28, 366, "Arrow = velocity over 0.10 s", MUTED, 18)
    contour = "Unavailable" if ellipse is None else f"{ellipse[0]:.1f} px"
    label(28, 402, f"95% ellipse   /   major radius   {contour}", LIMIT, 18)
    draw.line((28, 435, 452, 435), GRID)

    w, h = ref["court_size"]
    label(28, 470, "PLAYER FOOT POSITIONS", MUTED, 17)
    label(28, 507, f"{w:g} x {h:g} {ref['units']}    /    +X right    +Y up")
    scale = min(396 / w, 264 / h)

    def floor(x, y):
        return 240 + (x - w / 2) * scale, 675 + (h / 2 - y) * scale

    draw.rectangle([floor(0, h), floor(w, 0)], fill="#193747", outline=MUTED)
    left, bottom, right, top = ref.get("region", (0, 0, w, h))
    draw.rectangle([floor(left, top), floor(right, bottom)], fill="#204E57", outline=TRACK, width=2)
    count = 0
    for p in players:
        xy = _point(p, "X", "Y")
        if xy and 0 <= xy[0] <= w and 0 <= xy[1] <= h:
            x, y = floor(*xy)
            color = TEAMS.get(p["team"], PAPER)
            draw.ellipse((x-6, y-6, x+6, y+6), color, INK, 2)
            label(x + (9 if x < 370 else -9), y, p["player_id"], color, 16,
                  "lm" if x < 370 else "rm")
            count += 1
    label(28, 844, "Outside teal outline = extrapolated", MUTED, 17)
    label(28, 875, f"{count} of {len(players)} players on map", size=17)
    return panel


def _overlay(source, frame, players, ball, ref, trail):
    width, height = source.width, source.height
    scale = min(1440 / width, 900 / height)
    w, h = round(width * scale), round(height * scale)
    canvas = np.full((900, 1920, 3), (16, 34, 49), dtype=np.uint8)
    x, y = (1440 - w) // 2, (900 - h) // 2
    view = canvas[y:y+h, x:x+w]
    view[:] = source.reformat(width=w, height=h, format="rgb24").to_ndarray()

    def pixel(u, v):
        return round(u * scale), round(v * scale)

    if frame.get("moving_rim") is not None:
        l, t, r, b = frame["moving_rim"]
        cv2.rectangle(view, pixel(l, t), pixel(r, b), (247, 196, 94), 2, cv2.LINE_AA)
    for p in players:
        color = tuple(bytes.fromhex(TEAMS.get(p["team"], PAPER)[1:]))
        a, b = pixel(p["x1"], p["y1"]), pixel(p["x2"], p["y2"])
        cv2.rectangle(view, a, b, color, 2, cv2.LINE_AA)
        text = f"{p['player_id']} / {p['team'] or '?'}"
        length = cv2.getTextSize(text, 0, .49, 1)[0][0]
        tx, ty = max(0, min(w-length-9, a[0])), max(21, a[1])
        cv2.rectangle(view, (tx, ty-21), (tx+length+8, ty), (16, 34, 49), -1)
        cv2.putText(view, text, (tx+4, ty-5), 0, .49, color, 1, cv2.LINE_AA)

    xy = _point(ball, "u", "v")
    raw = _point(ball, "raw_u", "raw_v")
    shape = _ellipse(ball) if xy else None
    if xy:
        t = frame["timestamp_s"]
        pos = pixel(*xy)
        trail.append((t, pos))
        while t - trail[0][0] > .5:
            trail.popleft()
        teal = (71, 237, 211)
        cv2.polylines(view, [np.int32([pt for _, pt in trail])], False, teal, 2, cv2.LINE_AA)
        if shape:
            major, minor, angle = shape
            cv2.ellipse(view, pos, pixel(major, minor), angle, 0, 360, (209, 170, 255), 2, cv2.LINE_AA)
        velocity = _point(ball, "vu", "vv")
        if velocity:
            end = pixel(xy[0] + .1 * velocity[0], xy[1] + .1 * velocity[1])
            cv2.arrowedLine(view, pos, end, teal, 2, cv2.LINE_AA)
        cv2.circle(view, pos, 12, teal, 3, cv2.LINE_AA)
    else:
        trail.clear()
    if raw:
        cv2.drawMarker(view, pixel(*raw), (255, 174, 86), cv2.MARKER_CROSS, 15, 3, cv2.LINE_AA)
    canvas[:, 1440:] = np.asarray(_panel(frame, players, ball, ref, shape))
    return canvas


def _plots(out, balls, labels):
    times = [b["timestamp_s"] for b in balls]
    start, end = times[0], times[-1]
    font, title = ImageFont.load_default(size=20), ImageFont.load_default(size=32)

    def plot(filename, heading, rows):
        image = Image.new("RGB", (1440, 160 + 320 * len(rows)), INK)
        draw = ImageDraw.Draw(image)
        draw.text((40, 28), heading, PAPER, font=title)
        for i, (caption, series) in enumerate(rows):
            top = 130 + 320 * i
            draw.text((40, top-42), caption, PAPER, font=font)
            values = [v for _, _, data, _ in series for v in data if v is not None]
            low, high = min([0, *values]), max([0, *values])
            if low == high:
                high += 1
            for j in range(5):
                y = top + 55 * j
                draw.line((125, y, 1380, y), GRID)
                draw.text((109, y), f"{high - (high-low)*j/4:.4g}", MUTED, font, "rm")
            for j in range(6):
                x = 125 + 251 * j
                draw.line((x, top, x, top+220), GRID)
                draw.text((x, top+245), f"{start + (end-start)*j/5:.3f}", MUTED, font, "mm")
            for j, (name, color, data, dots) in enumerate(series):
                draw.text((1380-j*260, top-42), name, color, font, "ra")
                prev = None
                for t, value in zip(times, data):
                    if value is None:
                        prev = None
                        continue
                    x = 125 + 1255 * (t-start) / (end-start or 1)
                    y = top + 220 * (high-value) / (high-low)
                    if prev and not dots:
                        draw.line([prev, (x, y)], color, 3)
                    r = 5 if dots else 2
                    draw.ellipse((x-r, y-r, x+r, y+r), color)
                    prev = x, y
            if not values:
                draw.text((752, top+110), "No matching observations", PAPER, font, "mm")
        draw.text((752, image.height-34), "Source time (s)", MUTED, font, "mm")
        image.save(out / filename)

    def line(key, color):
        return key, color, [b[key] for b in balls], False

    plot("trajectory.png", "Ball trajectory in the source image", [
        (axis + " (px)", [(name, color, [b[prefix+k] for b in balls], dots)
                         for name, color, prefix, dots in (
                             ("Reconstructed", TRACK, "", False), ("Raw", RAW, "raw_", True))])
        for axis, k in (("Horizontal", "u"), ("Vertical, positive down", "v"))])
    plot("motion.png", "Ball motion in image coordinates", [
        ("Velocity (px/s)", [line("vu", TRACK), line("vv", RAW)]),
        ("Acceleration (px/s^2)", [line("au", TRACK), line("av", RAW)])])
    radii = [_ellipse(b) if b["u"] is not None else None for b in balls]
    plot("uncertainty.png", "Position uncertainty", [
        ("95% ellipse (px)", [(name, color, [r[i] if r else None for r in radii], False)
                              for i, (name, color) in enumerate((("Major radius", LIMIT),
                                                                  ("Minor radius", TRACK)))])])
    errors = []
    for name, color, prefix in (("Reconstructed", TRACK, ""), ("Raw", RAW, "raw_")):
        data = []
        for b in balls:
            xy = _point(b, prefix+"u", prefix+"v")
            label = labels.get(b["frame_id"])
            data.append(dist(xy, label) if xy and label is not None else None)
        errors.append((name, color, data, True))
    plot("error_vs_labels.png", "Ball center error on labeled frames", [("Distance (px)", errors)])


def render(video, out, frames, players, balls, ref, labels, *, events=()):
    """Encode the contiguous interval using original PTS relative to its first frame."""
    if not frames or len(frames) != len(balls):
        raise ValueError("Expected one ball row per frame")
    first = frames[0]["frame_id"]
    grouped = defaultdict(list)
    for p in players:
        if not first <= p["frame_id"] < first + len(frames):
            raise ValueError("Player frame outside the source interval")
        grouped[p["frame_id"]].append(p)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "annotated_tracking.mp4"
    trail = deque()
    ordered = iter(sorted(events, key=lambda e: e["end_frame_id"]))
    next_event = next(ordered, None)
    latest_event = None
    with av.open(str(video)) as src, av.open(str(path), "w") as dst:
        stream = src.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        rate = stream.average_rate or Fraction(30)
        if len(frames) > 1:
            duration = frames[-1]["timestamp_s"] - frames[0]["timestamp_s"]
            if duration <= 0:
                raise ValueError("Expected increasing timestamps")
            rate = Fraction((len(frames) - 1) / duration)
        output = dst.add_stream("libx264", rate=rate.limit_denominator(1000))
        output.codec_context.width, output.codec_context.height = 1920, 900
        output.codec_context.pix_fmt = "yuv420p"
        output.codec_context.options = {"preset": "veryfast", "crf": "19"}
        output.codec_context.time_base = CLOCK
        count = 0
        for index, source in enumerate(src.decode(stream)):
            if source.time is None:
                raise ValueError(f"No presentation timestamp at {index}")
            if index == 0:
                origin = source.time
            if index < first:
                continue
            if "image_size" in ref and tuple(ref["image_size"]) != (source.width, source.height):
                raise ValueError("Source dimensions do not match the calibration")
            frame, ball = frames[count], balls[count]
            t = source.time - origin
            for row in (frame, ball, *grouped[index]):
                if row["frame_id"] != index or not isclose(row["timestamp_s"], t, abs_tol=1e-6):
                    raise ValueError(f"Source frame or timestamp mismatch at {index}")
            rgb = _overlay(source, frame, grouped[index], ball, ref, trail)
            while next_event is not None and next_event["end_frame_id"] <= index:
                latest_event = next_event
                next_event = next(ordered, None)
            if latest_event and t - latest_event["end_timestamp_s"] <= 1.7:
                event = latest_event
                status = "REVIEWED" if event.get("input_mode") == "reviewed" else event["status"]
                caption = f"{event['event_id']}  {event['event_type'].replace('_', ' ')}  {status}"
                if event["outcome"]:
                    caption += f"  {event['outcome']}"
                if event.get("player_id") and any(row["kind"] == "shooter_release" for row in event.get("evidence", ())):
                    caption += f"  {event['player_id']}  +{event['points']}"
                cv2.rectangle(rgb, (25, 20), (860, 61), (16, 34, 49), -1)
                cv2.putText(rgb, caption, (36, 49), 0, .75, (246, 248, 250), 2, cv2.LINE_AA)
            result = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            result.time_base = CLOCK
            result.pts = round((t - frames[0]["timestamp_s"]) / CLOCK)
            dst.mux(output.encode(result))
            count += 1
            if count == len(frames):
                break
        if count != len(frames):
            raise ValueError(f"Source ended after {count} of {len(frames)} requested frames")
        dst.mux(output.encode())
    with av.open(str(path)) as encoded:
        if encoded.streams.video[0].frames != len(frames):
            raise ValueError("Encoded frame count mismatch")
    _plots(out, balls, labels)
