"""Estimate native court and rim geometry from calibrated views of a panning camera."""
import argparse
import json
from contextlib import closing
from hashlib import file_digest
from itertools import groupby
from math import isfinite
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from configs.config import CONTROL_MAX_STEP_S
from geometry.calibration import fit_calibration


def frames(video, start, end, width):
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        origin = None
        for index, frame in enumerate(container.decode(stream)):
            if frame.time is None:
                raise ValueError("Video frame has no presentation timestamp")
            if origin is None:
                origin = frame.time
            timestamp = round(frame.time - origin, 9)
            if timestamp >= end:
                break
            if timestamp >= start:
                size = frame.width, frame.height
                height = round(size[1] * width / size[0])
                gray = frame.reformat(width=width, height=height, format="gray").to_ndarray()
                yield index, timestamp, size, gray


def fit_registration(reference, current, matcher):
    ref_points, ref_desc = reference
    cur_points, cur_desc = current
    if ref_desc is None or cur_desc is None or len(cur_desc) < 2:
        return None
    matches = [pair[0] for pair in matcher.knnMatch(ref_desc, cur_desc, k=2)
               if len(pair) == 2 and pair[0].distance < .72 * pair[1].distance]
    if len(matches) < 42:
        return None
    src = np.float32([ref_points[m.queryIdx].pt for m in matches])
    dst = np.float32([cur_points[m.trainIdx].pt for m in matches])
    train = (src[:, 0] // 54 + src[:, 1] // 40) % 3 != 0
    if train.sum() < 26 or (~train).sum() < 10:
        return None
    transform, inliers = cv2.findHomography(src[train], dst[train], cv2.RANSAC, 1.6)
    if transform is None or inliers.sum() < 22 or inliers.mean() < .65:
        return None
    predicted = cv2.perspectiveTransform(src[~train, None], transform)[:, 0]
    errors = np.linalg.norm(predicted - dst[~train], axis=1)
    valid = errors <= 2
    points = dst[~train][valid]
    if valid.sum() < 10 or valid.mean() < .65 or (np.ptp(points, axis=0) < [155, 45]).any():
        return None
    if not np.isfinite(transform).all() or abs(np.linalg.det(transform)) < 1e-8:
        return None
    return transform, int(valid.sum()), float(np.median(errors[valid]))


def geometry(model, rim, native, size):
    transform = np.linalg.inv(native)
    result = np.asarray(model["image_to_court"]) @ transform
    if not np.isfinite(result).all():
        raise ValueError("Invalid projected court")
    box = None
    if rim is not None:
        l, t, r, b = rim
        corners = np.array([[l,t],[r,t],[r,b],[l,b]], dtype=float)
        homogeneous = np.column_stack((corners, np.ones(4))) @ native.T
        if np.min(homogeneous[:, 2]) > 1e-6 or np.max(homogeneous[:, 2]) < -1e-6:
            points = homogeneous[:, :2] / homogeneous[:, 2, None]
            low, high = points.min(axis=0), points.max(axis=0)
            if (low >= 0).all() and (high < size).all() and (high - low > 2).all():
                box = [*low.tolist(), *high.tolist()]
    return result.ravel().tolist(), box


def calibrate(video, spec, start, end):
    """Register each frame independently and retain explicit gaps."""
    if not all(map(isfinite, (start, end))) or not 0 <= start < end:
        raise ValueError("Expected a positive finite source interval")
    cv2.setNumThreads(2)
    cv2.setRNGSeed(0)
    detector = cv2.ORB_create(nfeatures=1050)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    width = 640

    def features(gray):
        mask = np.zeros_like(gray)
        h, w = gray.shape
        for left, top, right, bottom in spec["registration_regions"]:
            mask[round(top*h):round(bottom*h), round(left*w):round(right*w)] = 255
        return detector.detectAndCompute(gray, mask)

    anchors = []
    for anchor in spec["anchors"]:
        model = fit_calibration(anchor["court"])
        ref = model["reference"]
        t = ref["timestamp_s"]
        with closing(frames(video, t, t + .25, width)) as images:
            frame = next(images, None)
        if frame is None or frame[:3] != (ref["frame_id"], t, tuple(ref["image_size"])):
            raise ValueError("Camera anchor does not match native source frame")
        rim = anchor.get("rim")
        w, h = frame[2]
        if rim is not None and (len(rim) != 4 or not all(map(isfinite, rim))
                                or not (0 <= rim[0] < rim[2] < w and 0 <= rim[1] < rim[3] < h)):
            raise ValueError("Anchor rim must be inside its source image")
        anchors.append((anchor["id"], model, rim, features(frame[3])))
    if not anchors or len({a[0] for a in anchors}) != len(anchors):
        raise ValueError("Supply unique camera anchors")
    coordinates = {(a[1]["reference"]["units"], tuple(a[1]["reference"]["court_size"]),
                    tuple(a[1]["reference"]["image_size"])) for a in anchors}
    if len(coordinates) != 1:
        raise ValueError("Camera anchors must share court coordinates and raster size")
    size = next(iter(coordinates))[2]
    for frame_id, timestamp, raster, gray in frames(video, start, end, width):
        if raster != size:
            raise ValueError("Resolution changed during calibration")
        current = features(gray)
        match = max(((result[1], -result[2], i, result[0])
                     for i, (_, _, _, ref) in enumerate(anchors)
                     if (result := fit_registration(ref, current, matcher))), default=None,
                    key=lambda item: item[:2])
        row = dict(frame_id=frame_id, timestamp_s=timestamp, anchor_id=None, image_to_court=None,
                   image_to_anchor=None, rim=None, holdout_inliers=None, holdout_error_px=None)
        if match is not None:
            count, error, i, matrix = match
            name, model, rim, _ = anchors[i]
            scale = np.diag([gray.shape[1]/size[0], gray.shape[0]/size[1], 1])
            native = np.linalg.solve(scale, matrix @ scale)
            floor, box = geometry(model, rim, native, size)
            row.update(anchor_id=name, image_to_court=floor, rim=box,
                       image_to_anchor=np.linalg.inv(native).ravel().tolist(),
                       holdout_inliers=count, holdout_error_px=-error*size[0]/width)
        yield row


def camera_metadata(video, spec):
    with video.open("rb") as file:
        return {b"video_sha256": file_digest(file, "sha256").hexdigest().encode(),
                b"anchor_rims": json.dumps({a["id"]: a.get("rim") for a in spec["anchors"]}).encode(),
                b"court": json.dumps({k: spec["anchors"][0]["court"][k]
                                      for k in ("image_size", "court_size", "units")}).encode()}


def load_camera_timeline(path, capture, reference):
    table = pq.read_table(path)
    metadata = table.schema.metadata or {}
    if metadata.get(b"video_sha256") != capture["video_sha256"].encode():
        raise ValueError("Moving geometry belongs to a different recording")
    court = json.loads(metadata[b"court"])
    if any(court[k] != reference[k] for k in court):
        raise ValueError("Moving geometry uses different court coordinates")
    return table.to_pylist(), json.loads(metadata[b"anchor_rims"])


def rim_segments(evidence, camera, anchor_rims, *, bridge_missing_frame=False):
    """Stabilize rim evidence locally and break flight at a view change or gap."""
    def key(pair):
        _, geometry = pair
        return geometry["anchor_id"] if geometry["rim"] is not None else None

    pairs = list(zip(evidence, camera, strict=True))
    anchors = [key(pair) for pair in pairs]
    if bridge_missing_frame:
        for index, (frame, _) in enumerate(pairs[1:-1], 1):
            before, after = pairs[index - 1][0], pairs[index + 1][0]
            if (anchors[index] is None and anchors[index - 1] is not None
                    and anchors[index - 1] == anchors[index + 1]
                    and frame["state"] == "MISSING"
                    and frame.get("ball_u") is None and frame.get("ball_v") is None
                    and after["frame_id"] - before["frame_id"] == 2
                    and after["timestamp_s"] - before["timestamp_s"] <= CONTROL_MAX_STEP_S):
                # Retain the explicit missing observation inside the same view.
                anchors[index] = anchors[index - 1]
    for anchor, group in groupby(zip(anchors, pairs, strict=True), key=lambda item: item[0]):
        if anchor is None or anchor_rims.get(anchor) is None:
            continue
        stabilized = []
        for _, (frame, row) in group:
            copy = dict(frame)
            if frame.get("ball_u") is not None and frame.get("ball_v") is not None:
                point = np.reshape(row["image_to_anchor"], (3, 3)) @ [frame["ball_u"], frame["ball_v"], 1]
                copy.update(native_ball=(frame["ball_u"], frame["ball_v"]), ball_u=None, ball_v=None)
                if np.isfinite(point).all() and abs(point[2]) > 1e-6:
                    copy.update(ball_u=float(point[0]/point[2]), ball_v=float(point[1]/point[2]))
            stabilized.append(copy)
        yield stabilized, anchor_rims[anchor]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "anchors", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    args = parser.parse_args()
    spec = json.loads(args.anchors.read_text(encoding="utf-8-sig"))
    rows = list(calibrate(args.video, spec, args.start, args.end))
    if not rows:
        raise ValueError("Empty moving-camera interval")
    schema = pa.schema([(field, pa.int64() if field in ("frame_id", "holdout_inliers")
                         else pa.string() if field == "anchor_id"
                         else pa.list_(pa.float64()) if field in ("image_to_court", "image_to_anchor", "rim")
                         else pa.float64()) for field in rows[0]])
    with args.output.open("xb") as file:
        pq.write_table(pa.Table.from_pylist(rows, schema=schema.with_metadata(camera_metadata(args.video, spec))), file)
    print(json.dumps(dict(frames=len(rows), registered=sum(r["anchor_id"] is not None for r in rows),
                          visible_rim=sum(r["rim"] is not None for r in rows))))


if __name__ == "__main__":
    main()
