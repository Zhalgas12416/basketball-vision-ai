"""Small known camera and moving patches for a reproducible run without footage."""

import numpy as np
from PIL import Image, ImageDraw

from adapters.base_tracker import Observation
from adapters.video import VideoFrame


def demo_inputs():
    spec = {
        "clip_id": "demo", "frame_id": 0, "timestamp_s": 0.0, "image_size": [960, 600],
        "court_size": [28, 15], "units": "m",
        "landmarks": [
            {"name": "A", "xy": [0, 0], "uv": [60, 525]},
            {"name": "B", "xy": [28, 0], "uv": [900, 525]},
            {"name": "C", "xy": [28, 15], "uv": [760, 150]},
            {"name": "D", "xy": [0, 15], "uv": [200, 150]},
            {"name": "Centre", "xy": [14, 7.5], "uv": [480, 300], "check": True},
        ],
    }
    seeds = {"A1": [255, 299, 289, 375], "B1": [661, 239, 695, 315]}
    return spec, seeds


def demo_frames():
    background = Image.new("RGB", (960, 600), "#132434")
    draw = ImageDraw.Draw(background)
    draw.polygon([(60, 525), (900, 525), (760, 150), (200, 150)], fill="#98613b",
                 outline="white", width=3)
    draw.line((480, 150, 480, 525), fill="white", width=2)
    draw.ellipse((438, 260, 522, 340), outline="white", width=2)
    draw.text((40, 42), "SYNTHETIC COURT    /    CPU TRACKING TEST", fill="white")
    rng = np.random.default_rng(4)
    patches = []
    for color in ([10, 148, 149], [191, 66, 25]):
        pixels = rng.integers(0, 60, (76, 34, 1)) + np.array(color)
        patches.append(Image.fromarray(pixels.astype("uint8")))
    for i in range(48):
        image = background.copy()
        image.paste(patches[0], (255 + 4 * i, 299))
        image.paste(patches[1], (661 - 3 * i, 239))
        if 18 <= i < 30:
            ImageDraw.Draw(image).ellipse(_ball_box(i), fill="#ff813b", outline="#301c14")
        yield VideoFrame(i, i / 24, image)


def _ball_box(i):
    u = 372 + 19 * (i - 18)
    return u - 8, 245, u + 8, 261


def demo_ball(clip_id, frame):
    """Synthetic known boxes, available for only half a second."""
    if 18 <= frame.frame_id < 30:
        yield Observation(clip_id, frame.frame_id, frame.timestamp_s, "basketball",
                          _ball_box(frame.frame_id), "fallback", confidence=1.0)
