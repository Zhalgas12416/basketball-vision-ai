"""CPU detector for the fixed OpenCV Zoo YOLOX-S export (COCO, raw predictions)."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

from .base_tracker import Observation
from configs import config

MODEL = Path("weights/object_detection_yolox_2022nov.onnx")
SHA256 = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
URL = ("https://huggingface.co/opencv/object_detection_yolox/resolve/"
       "78c368f74ce73ee28fc7a1be418a598c71b58b52/" + MODEL.name)


def fetch_model():
    """Explicit download only. Do not replace a different file at the same path."""
    if not MODEL.exists():
        with urlopen(URL, timeout=60) as response:
            data = response.read(36_000_000)
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("Unexpected YOLOX model checksum")
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        with MODEL.open("xb") as dest:
            dest.write(data)
    verify_model()


def verify_model():
    if not MODEL.is_file():
        raise ValueError("Run python main.py fetch-yolox to get the OpenCV Zoo weights")
    with MODEL.open("rb") as model:
        if hashlib.file_digest(model, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Unexpected YOLOX model checksum at {MODEL}")


# Each cell predicts centre offsets and log side lengths at its own stride.
SCALES = (8, 16, 32)
GRID = np.concatenate([np.indices((640 // s, 640 // s))[::-1].reshape(2, -1).T
                       for s in SCALES])                                      # (8400, 2)
STRIDES = np.repeat(SCALES, [(640 // s) ** 2 for s in SCALES])[:, None]        # (8400, 1)


def decode(raw, image_size, resized_size, person_threshold, ball_threshold):
    if raw.shape != (1, 8400, 85) or not np.isfinite(raw).all():
        raise ValueError("Expected finite raw COCO YOLOX-S output (1, 8400, 85)")
    predictions = raw[0]                                                     # (8400, 85)
    classes = predictions[:, 5:].argmax(axis=1)
    scale = np.array(image_size) / resized_size                              # (2,)
    for c, label, threshold in [(0, "player", person_threshold), (32, "basketball", ball_threshold)]:
        scores = predictions[:, 4] * predictions[:, 5 + c]
        keep = (classes == c) & (scores >= threshold) & (scores > 0)
        local = predictions[keep]                                            # (K, 85)
        center = (local[:, :2] + GRID[keep]) * STRIDES[keep] * scale
        half = np.exp(local[:, 2:4].clip(-16, 16)) * STRIDES[keep] * scale / 2
        top = (center - half).clip(0, image_size)
        bottom = (center + half).clip(0, image_size)
        valid = ((bottom - top) >= 1).all(axis=1)
        if not valid.any():
            continue
        boxes = np.column_stack((top[valid], bottom[valid] - top[valid]))
        confidences = scores[keep][valid].tolist()
        indices = cv2.dnn.NMSBoxes(boxes.tolist(), confidences, 0.0, config.NMS_IOU)
        for i in indices:
            x, y, w, h = boxes[i]
            yield label, (x, y, min(x+w, image_size[0]), min(y+h, image_size[1])), confidences[i]
            if label == "basketball":
                break


def _network():
    verify_model()
    net = cv2.dnn.readNetFromONNX(str(MODEL))
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net


def _infer(net, image, person_threshold, ball_threshold):
    width, height = image.size
    ratio = 640 / max(width, height)
    w, h = max(1, round(width * ratio)), max(1, round(height * ratio))
    # This export uses RGB in [0,255] and padding only below and to the right.
    rgb = np.full((640, 640, 3), 114, np.uint8)
    rgb[:h, :w] = cv2.resize(np.asarray(image), (w, h))
    net.setInput(cv2.dnn.blobFromImage(rgb))                              # (1, 3, 640, 640)
    return decode(net.forward(), (width, height), (w, h), person_threshold, ball_threshold)


def load_ball_roi(region, threshold=config.BALL_MIN_CONFIDENCE):
    """Search a fixed crop at higher effective resolution on ball gaps only."""
    u, v, right, bottom = region
    if not (0 <= u < right and 0 <= v < bottom and 0 <= threshold <= 1):
        raise ValueError("Use a positive ball search rectangle and threshold in [0,1]")
    net = _network()

    def detect(clip_id, frame):
        if right > frame.image.width or bottom > frame.image.height:
            raise ValueError("Ball search rectangle extends past the original image")
        for label, box, score in _infer(net, frame.image.crop(region), 1.0, threshold):
            if label == "basketball":
                original = np.asarray(box) + [u, v, u, v]
                yield Observation(clip_id, frame.frame_id, frame.timestamp_s, label, original,
                                  "fallback", confidence=score)

    return detect


def detect_frames(frames, clip_id, *, person_threshold=config.PERSON_MIN_SCORE,
                  ball_threshold=config.BALL_MIN_CONFIDENCE,
                  player_views="full", player_height=None):
    """Person proposals include referees or bystanders. IDs are assigned downstream."""
    if not 0 <= person_threshold <= 1 or not 0 <= ball_threshold <= 1:
        raise ValueError("Confidence thresholds must be in [0, 1]")
    net = _network()
    for frame in frames:
        hits = _infer(net, frame.image, person_threshold, ball_threshold)
        rows = [Observation(clip_id, frame.frame_id, frame.timestamp_s, label, box,
                            "yolox", confidence=score) for label, box, score in hits]
        if player_views != "full" or player_height is not None:
            from adapters.multiscale import height_filter, proposals
            boxes = [[*r.bbox_xyxy, r.confidence] for r in rows if r.label == "player"]
            if player_views != "full":
                boxes = proposals(net, np.asarray(frame.image), modes=(player_views,),
                                  full_boxes=boxes)[player_views]
            if player_height is not None:
                boxes = height_filter(boxes, frame.image.height, player_height)
            rows = [r for r in rows if r.label != "player"]
            rows.extend(Observation(clip_id, frame.frame_id, frame.timestamp_s, "player",
                                    b[:4], "yolox", confidence=b[4]) for b in boxes
                        if b[4] >= person_threshold)
        yield frame, rows
