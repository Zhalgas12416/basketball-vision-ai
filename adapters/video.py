"""Stream full-size RGB frames on the recording's own presentation timeline."""

from collections.abc import Collection, Iterator
from contextlib import closing
from dataclasses import dataclass
from math import isfinite
from numbers import Integral
from pathlib import Path

import cv2
from PIL import Image


@dataclass(frozen=True)
class VideoFrame:
    frame_id: int             # Original zero-based decode index, even after sampling
    timestamp_s: float        # Seconds since the first frame's presentation timestamp
    image: Image.Image        # RGB, array shape (height, width, 3)
    ball_roi: tuple[int, int, int, int] | None = None  # original pixel edges, exclusive right/bottom


def iter_frames(
    path: str | Path, start_s: float = 0.0, end_s: float | None = None, *, every: int = 1,
    frame_ids: Collection[int] | None = None,
) -> Iterator[VideoFrame]:
    """Yield every nth frame in [start_s, end_s), starting with the first in range.

    Decode from the beginning to preserve original frame IDs on variable-rate clips.
    Convert only selected frames to RGB. Never approximate times using nominal FPS.
    """
    if not isfinite(start_s) or start_s < 0:
        raise ValueError("start_s must be finite and nonnegative")
    if end_s is not None and (not isfinite(end_s) or end_s <= start_s):
        raise ValueError("end_s must be finite and greater than start_s")
    if isinstance(every, bool) or not isinstance(every, Integral) or every < 1:
        raise ValueError("every must be a positive integer")

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not video.isOpened():
            raise ValueError(f"Cannot open video {path}")
        origin_ms = None
        first_in_range = None
        previous_s = -1.0
        index = -1
        while video.grab():
            index += 1
            pts_ms = video.get(cv2.CAP_PROP_POS_MSEC)
            if not isfinite(pts_ms):
                raise ValueError(f"Missing timestamp on frame {index}")
            if origin_ms is None:
                origin_ms = pts_ms
            # Remove floating-point noise at exact interval boundaries such as 7.0 s.
            time_s = round((pts_ms - origin_ms) / 1000, 9)
            if time_s <= previous_s:
                raise ValueError(f"Timestamps must increase at frame {index}")
            previous_s = time_s
            if time_s < start_s:
                continue
            if end_s is not None and time_s >= end_s:
                break
            if first_in_range is None:
                first_in_range = index
            if (index - first_in_range) % every == 0 and (frame_ids is None or index in frame_ids):
                ok, bgr = video.retrieve()              # (height, width, 3)
                if not ok:
                    raise ValueError(f"Cannot retrieve frame {index}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                yield VideoFrame(index, time_s, Image.fromarray(rgb))
        if index < 0:
            raise ValueError(f"No decodable video frames in {path}")
    finally:
        video.release()


def read_reference(path: str | Path, time_s: float) -> VideoFrame:
    """Return the first frame at or after time_s, closing the decoder immediately."""
    with closing(iter_frames(path, start_s=time_s)) as frames:
        result = next(frames, None)
    if result is None:
        raise ValueError(f"No video frame at or after {time_s:g} s in {path}")
    return result
