"""CPU ball fallback for ortizeg's basketball-trained YOLOX-M 640 export."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

from .base_tracker import Observation


MODEL = Path("weights/yolox_m_basketball_640.onnx")
URL = ("https://huggingface.co/ortizeg/basketball-yolox-m-640/resolve/"
       "ad60ffd84c819ed2e0e73e90ef872a99810eae60/" + MODEL.name)
SHA256 = "5f2f05c6890f513a06e6c94154363b351c1eefde0c57b2c9b16c2d48557d5c77"


def verify_model():
    if not MODEL.is_file():
        raise ValueError("Run python main.py fetch-basketball to install YOLOX-M")
    with MODEL.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected basketball YOLOX-M checksum")


def fetch_model():
    if not MODEL.exists():
        with urlopen(URL, timeout=120) as response:
            data = response.read(101_223_227)
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("Unexpected basketball YOLOX-M download")
        MODEL.parent.mkdir(exist_ok=True)
        with MODEL.open("xb") as stream:
            stream.write(data)
    verify_model()


def decode(raw, region, resized, threshold):
    # Export already applied grid and stride. Columns are cx,cy,w,h,obj,10 classes.
    if raw.shape != (1, 8400, 15) or not np.isfinite(raw).all():
        raise ValueError("Expected finite basketball YOLOX-M output (1, 8400, 15)")
    predictions = raw[0]
    cls = predictions[:, 5:].argmax(axis=1)       # (8400,)
    score = predictions[:, 4] * predictions[:, 5]  # objectness times P(ball)
    xy = predictions[:, :2]                       # (8400, 2) resized pixels
    wh = predictions[:, 2:4]
    # Class 0 is ball. Class 1 is a distinct ball-in-basket annotation.
    valid = ((cls == 0) & (score >= threshold) & (score > 0)
             & (xy >= 0).all(axis=1) & (xy < resized).all(axis=1)
             & (wh > 0).all(axis=1) & (wh <= resized).all(axis=1))
    if not valid.any():
        return None
    i = np.argmax(np.where(valid, score, -1))
    start = np.array(region[:2])
    size = np.array(region[2:]) - start
    edges = np.stack([xy[i] - wh[i]/2, xy[i] + wh[i]/2])  # (2, 2)
    box = start + np.clip(edges / resized, 0, 1) * size
    return box.ravel(), float(score[i])


def load_specialist(region, threshold, *, color_filter=None, counts=None):
    """Optionally try the cheaper color filter before running the ONNX network."""
    left, top, right, bottom = region
    if not (0 <= left < right and 0 <= top < bottom and 0 <= threshold <= 1):
        raise ValueError("Invalid specialist crop or threshold")
    verify_model()
    net = cv2.dnn.readNetFromONNX(str(MODEL))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    ratio = 640 / max(right - left, bottom - top)
    w, h = [max(1, round(s * ratio)) for s in (right - left, bottom - top)]

    def detect(clip_id, frame):
        window = frame.ball_roi or region
        if (window[2] - window[0], window[3] - window[1]) != (right - left, bottom - top):
            raise ValueError("Specialist window size changed")
        if min(window[:2]) < 0 or window[2] > frame.image.width or window[3] > frame.image.height:
            raise ValueError("Specialist crop extends outside the frame")
        if color_filter is not None:
            candidates = color_filter(clip_id, frame)
            if candidates:
                return candidates
        if counts is not None:
            counts["calls"] += 1
        bgr = np.full((640, 640, 3), 114, dtype=np.uint8)
        rgb = np.asarray(frame.image.crop(window))
        bgr[:h, :w] = cv2.resize(rgb, (w, h))[:, :, ::-1]
        net.setInput(cv2.dnn.blobFromImage(bgr))  # (1, 3, 640, 640), float32 BGR
        hit = decode(net.forward(), window, (w, h), threshold)
        if hit is None:
            return []
        if counts is not None:
            counts["boxes"] += 1
        box, score = hit
        return [Observation(clip_id, frame.frame_id, frame.timestamp_s, "basketball",
                            box, "fallback", confidence=score)]

    return detect
