"""Write an offline review one preview at a time. Keep the original pixel grid."""

import base64
from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path

from PIL import Image


def _safe(value):
    # A clip name or ID must never be able to close the embedded JSON script.
    return json.dumps(value, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")


def read_review(path):
    """Read only the embedded JSON. Never execute code from a previous run."""
    html = Path(path).read_text(encoding="utf-8")
    payload = html.partition('<script type="application/json" id="data">')[2]
    return json.loads(payload.partition("</script>")[0])


def save_review(path, data):
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    Path(path).write_text(template.replace("__REVIEW_JSON__", _safe(data)), encoding="utf-8")


@contextmanager
def review_file(path, reference, tracker="template"):
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    before, after = template.split("__REVIEW_JSON__")
    info = {k: reference.get(k) for k in ("clip_id", "units", "court_size", "region", "image_size")}
    info["tracker"] = tracker
    with Path(path).open("w", encoding="utf-8") as stream:
        stream.write(before + _safe(info)[:-1] + ',"frames":[')
        first = True

        def append(frame, players, ball, *, hoops=(), ball_source=None, ball_roi=None):
            nonlocal first
            # The overlay uses original pixel coordinates even on a resized preview.
            preview = frame.image.copy()
            preview.thumbnail((960, 600), Image.Resampling.LANCZOS)
            buffer = BytesIO()
            preview.save(buffer, format="JPEG", quality=83)
            row = {
                "id": frame.frame_id, "t": frame.timestamp_s,
                "jpeg": base64.b64encode(buffer.getvalue()).decode("ascii"),
                "players": players, "ball": ball,
                "hoops": hoops, "ball_source": ball_source,
            }
            if ball_roi is not None:
                row["ball_roi"] = ball_roi
            stream.write(("" if first else ",") + _safe(row))
            first = False

        yield append
        stream.write("]}" + after)


def save_overlay(path, image, model, players=(), ball=None):
    from .debug_overlay import render_overlay

    spec = model["reference"]
    if list(image.size) != spec["image_size"]:
        raise ValueError("Reference resolution does not match the original landmark grid")
    points = [(("Check " if mark.get("check") else "") + mark["name"], mark["xy"], mark["uv"])
              for mark in spec["landmarks"]]
    feet = [(p["id"], p["foot"]) for p in players]
    overlay = render_overlay(
        image, model["court_to_image"], spec["court_size"], landmarks=points,
        players=feet, ball=ball, units=spec["units"], region=spec.get("region"),
        title=f"{spec['clip_id']}  /  {spec['timestamp_s']:.3f} s",
    )
    overlay.save(path)
