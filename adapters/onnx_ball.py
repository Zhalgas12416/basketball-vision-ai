"""Optional CPU ball detector for a local, raw YOLOv8 detection export.

Input is float32 RGB (1, 3, S, S) in [0, 1], letterboxed with gray 114.
The single (1, 4+C, N) output contains cx, cy, width, height in padded
pixels and class probabilities. Use strides 8/16/32, no objectness or NMS.
S must be a multiple of 32. At S=640 expect N=8400 candidates.
"""

from numbers import Integral
from pathlib import Path

import cv2
import numpy as np

from .base_tracker import Observation


def load_ball_detector(path, *, class_id=0, input_size=640):
    """Return detect(clip_id, frame). Use class_id=0 for a ball-only export."""
    if isinstance(class_id, bool) or not isinstance(class_id, Integral) or class_id < 0:
        raise ValueError("class_id must be a nonnegative integer")
    if not isinstance(input_size, Integral) or input_size < 32 or input_size % 32:
        raise ValueError("input_size must be a positive multiple of 32")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() != ".onnx":
        raise ValueError("Expected a local .onnx model")
    try:
        net = cv2.dnn.readNetFromONNX(str(path))
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    except cv2.error as exc:
        raise ValueError(f"OpenCV cannot load {path.name}") from exc
    if len(net.getUnconnectedOutLayersNames()) != 1:
        raise ValueError("Expected a single raw YOLO detection output")

    size = int(input_size)
    n = sum((size // stride) ** 2 for stride in (8, 16, 32))

    def detect(clip_id, frame):
        width, height = frame.image.size
        scale = size / max(width, height)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = (size - w) // 2, (size - h) // 2
        rgb = np.full((size, size, 3), 114, dtype=np.uint8)
        rgb[top:top + h, left:left + w] = cv2.resize(np.asarray(frame.image), (w, h))
        blob = cv2.dnn.blobFromImage(rgb, 1 / 255, swapRB=False)  # (1, 3, S, S)
        try:
            net.setInput(blob)
            raw = net.forward()
        except cv2.error as exc:
            raise ValueError(f"Cannot run this model at {size} x {size}") from exc
        if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] < 5 or raw.shape[2] != n:
            raise ValueError(f"Expected raw YOLO shape (1, 4+C, {n}), got {raw.shape}")
        scores = raw[0, 4:]                              # (C, N)
        if class_id >= len(scores):
            raise ValueError(f"class_id {class_id} outside {len(scores)} model classes")
        if raw.dtype.kind != "f" or not np.isfinite(raw).all() or np.any((scores < 0) | (scores > 1)):
            raise ValueError("Expected finite boxes and class probabilities in [0, 1]")

        # Reject padding and implausible boxes before ranking the remaining candidates.
        x, y, bw, bh = raw[0, :4].astype(float)         # each (N,)
        valid = ((scores.argmax(axis=0) == class_id) & (scores[class_id] > 0)
                 & (x >= left) & (x < left + w) & (y >= top) & (y < top + h)
                 & (bw >= 1) & (bw <= size) & (bh >= 1) & (bh <= size))
        if not valid.any():
            return []
        i = np.argmax(np.where(valid, scores[class_id], -1))
        # Invert the actual rounded resize separately along each axis.
        center = raw[0, :2, i].astype(float) - [left, top]
        half = raw[0, 2:4, i].astype(float) / 2
        edges = np.array([center - half, center + half]) / [w, h]
        box = (edges.clip(0, 1) * [width, height]).ravel()
        return [Observation(clip_id, frame.frame_id, frame.timestamp_s, "basketball",
                            box, "fallback", confidence=scores[class_id, i])]

    return detect
