"""Measure ball centers in short, bracketed gaps after an outside-rim descent."""

from collections import defaultdict

import cv2
import numpy as np

from adapters.launch_foreground import _detection, _project
from adapters.video import iter_frames


def recover_rebound_gaps(video, geometry, balls, exits, *, budget=24):
    matrices = {fid: np.asarray(row["image_to_anchor"]).reshape(3, 3)
                for fid, row in geometry.items() if row["image_to_anchor"] is not None}
    tasks, requested = {}, defaultdict(list)
    last_frame = max(balls)
    for exit_end in exits:
        exit_frame = exit_end["frame_id"]
        end = exit_end["timestamp_s"]+.75
        for fid in range(exit_frame+1, last_frame+1):
            time = balls[fid]["timestamp_s"]
            if len(tasks) >= budget or time > end:
                break
            if fid not in matrices or balls[fid]["raw_u"] is not None:
                continue
            left = next((i for i in range(fid-1, max(exit_frame-1, fid-5), -1) if balls[i]["accepted"]), None)
            right = next((i for i in range(fid+1, min(last_frame+1, fid+5)) if balls[i]["accepted"]), None)
            if left is None or right is None:
                continue
            first, last = geometry[left], geometry[right]
            anchor = first["anchor_id"]
            span = last["timestamp_s"]-first["timestamp_s"]
            if (not 0 < span <= .18 or any(i not in matrices or geometry[i]["anchor_id"] != anchor
                                           for i in range(left, right+1))):
                continue
            start, finish = (_project(matrices[i], (balls[i]["raw_u"], balls[i]["raw_v"])) for i in (left, right))
            dx, dy = finish-start
            if abs(dx) > 46 or not 3 <= dy <= 83:
                continue
            cx, cy = np.round(start+(finish-start)*(time-first["timestamp_s"])/span)
            shift = np.array([[1., 0., 44-cx], [0., 1., 44-cy], [0., 0., 1.]])
            key = exit_frame, fid
            tasks[key] = left, right, shift
            for idx, row in geometry.items():
                if idx not in matrices or row["anchor_id"] != anchor:
                    continue
                if idx == fid or (idx % 2 == 0 and .31 <= abs(row["timestamp_s"]-time) <= .78):
                    requested[idx].append(key)
    if not requested:
        return {}, 0

    images = defaultdict(dict)
    start, end = (geometry[fid]["timestamp_s"] for fid in (min(requested), max(requested)))
    seen = set()
    for frame in iter_frames(video, start, end+1e-7, frame_ids=requested):
        fid = frame.frame_id
        if abs(frame.timestamp_s-geometry[fid]["timestamp_s"]) > 1e-6:
            raise ValueError("Rebound crop differs from the native camera timestamp")
        seen.add(fid)
        rgb = np.asarray(frame.image)
        for key in requested[fid]:
            patch = cv2.warpPerspective(rgb, tasks[key][2] @ matrices[fid], (88, 88))
            images[key][fid] = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype(np.float32)
    if seen != requested.keys():
        raise ValueError("Source does not cover all rebound crop requests")

    recovered = defaultdict(list)
    for (exit_frame, fid), (left, right, shift) in tasks.items():
        images_at_gap = images[exit_frame, fid]
        background = [image for idx, image in images_at_gap.items() if idx != fid]
        if len(background) < 7:
            continue
        x, y, score = _detection(images_at_gap[fid], np.median(np.asarray(background), axis=0))
        if score < 8 or np.hypot(x-44, y-44) > 12:
            continue
        u, v = _project(np.linalg.inv(shift @ matrices[fid]), (x, y))
        recovered[exit_frame].append(dict(frame_id=fid, timestamp_s=geometry[fid]["timestamp_s"],
                                         raw_u=float(u), raw_v=float(v), foreground_score=score,
                                         before_frame_id=left, after_frame_id=right))
    return recovered, len(tasks)
