"""Frame observations shared by the tracker, ball detector and manual imports."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from typing import TypedDict

import numpy as np


class MaskRLE(TypedDict):
    size: list[int]    # [height, width]
    counts: list[int]  # Alternating background and foreground run lengths
    order: str


def encode_mask(mask: np.ndarray) -> MaskRLE:
    """Encode a binary (H, W) mask as uncompressed, column-major runs."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or not mask.size or not np.all((mask == 0) | (mask == 1)):
        raise ValueError("Expected a nonempty binary (H, W) mask")
    flat = mask.ravel(order="F")                           # (H * W,)
    boundaries = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.r_[0, boundaries, flat.size]).tolist()
    if flat[0]:
        counts.insert(0, 0)  # The first count always describes background.
    return {"size": list(mask.shape), "counts": counts, "order": "F"}


def _check_mask(rle: MaskRLE) -> MaskRLE:
    """Validate lengths before allocating the decoded frame."""
    if not isinstance(rle, dict) or rle.get("order") != "F":
        raise ValueError("Mask RLE must use column-major order F")
    size = np.asarray(rle.get("size"))
    counts = np.asarray(rle.get("counts"))
    if size.shape != (2,) or size.dtype.kind not in "iu" or np.any(size <= 0):
        raise ValueError("Mask size must be [height, width] with positive integers")
    if counts.ndim != 1 or not counts.size or counts.dtype.kind not in "iu":
        raise ValueError("Mask counts must be a nonempty integer vector")
    h, w = size.tolist()
    runs = counts.tolist()
    if runs[0] < 0 or np.any(counts[1:] <= 0) or sum(runs) != h * w:
        raise ValueError("Invalid run lengths for the mask size")
    return {"size": [h, w], "counts": runs, "order": "F"}


def decode_mask(rle: MaskRLE) -> np.ndarray:
    """Recover the original boolean mask in image indexing order [v, u]."""
    data = _check_mask(rle)
    runs = data["counts"]
    values = np.arange(len(runs)) % 2 == 1                 # (number of runs,)
    return np.repeat(values, runs).reshape(data["size"], order="F")  # (H, W)


def _finite_number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


@dataclass(frozen=True)
class Observation:
    """One frame-local detection. Boxes use pixel edges [x1, y1, x2, y2)."""

    clip_id: str
    frame_id: int
    timestamp_s: float
    label: str
    bbox_xyxy: tuple[float, float, float, float] | None
    source: str
    confidence: float | None = None
    temp_track_id: str | None = None
    mask_rle: MaskRLE | None = None

    def __post_init__(self):
        if not isinstance(self.clip_id, str) or not self.clip_id.strip():
            raise ValueError("clip_id must be a nonempty string")
        frame = self.frame_id
        if isinstance(frame, bool) or not isinstance(frame, Integral) or frame < 0:
            raise ValueError("frame_id must be a nonnegative integer")
        if not _finite_number(self.timestamp_s) or self.timestamp_s < 0:
            raise ValueError("timestamp_s must be finite and nonnegative")
        object.__setattr__(self, "frame_id", int(frame))
        object.__setattr__(self, "timestamp_s", float(self.timestamp_s))
        if self.label not in ("player", "basketball", "hoop", "referee"):
            raise ValueError(f"Unknown label {self.label!r}")
        if self.source not in ("sam", "fallback", "manual", "synthetic", "missing", "template", "flow", "yolox"):
            raise ValueError(f"Unknown source {self.source!r}")
        if self.source in ("fallback", "missing") and self.label != "basketball":
            raise ValueError("Only a basketball can be a fallback or missing row")
        if self.source == "missing":
            fields = (self.bbox_xyxy, self.confidence, self.temp_track_id, self.mask_rle)
            if any(v is not None for v in fields):
                raise ValueError("A missing ball must have null detection fields")
            return

        box = np.asarray(self.bbox_xyxy, dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError("Expected four finite pixel edges")
        if (box[:2] < 0).any() or (box[2:] <= box[:2]).any():
            raise ValueError("Expected 0 <= x1 < x2 and 0 <= y1 < y2")
        object.__setattr__(self, "bbox_xyxy", tuple(box.tolist()))
        if self.confidence is not None:
            if not _finite_number(self.confidence) or not 0 <= self.confidence <= 1:
                raise ValueError("confidence must be between 0 and 1")
            object.__setattr__(self, "confidence", float(self.confidence))
        track_id = self.temp_track_id
        if track_id is not None:
            if (isinstance(track_id, bool) or not isinstance(track_id, (str, Integral))
                    or not str(track_id).strip()):
                raise ValueError("temp_track_id must be a nonempty string or integer")
            object.__setattr__(self, "temp_track_id", str(track_id))
        if self.mask_rle is not None:
            object.__setattr__(self, "mask_rle", _check_mask(self.mask_rle))
