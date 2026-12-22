"""Recover visible ball centers between observed points around a registered rim."""

from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

from adapters.video import iter_frames


@dataclass(frozen=True)
class RimGap:
    before: int
    after: int
    one_sided: bool = False

    def missing(self):
        start = self.before if self.one_sided else self.before + 1
        return range(start, self.after)


@dataclass(frozen=True)
class RimObservation:
    u: float
    v: float
    foreground_score: float


def _relative(point, rim):
    left, top, right, bottom = rim
    width = right - left
    return (point - [(left + right)/2, (top + bottom)/2]) / width


def request_gaps(camera, coordinates, accepted, *, budget=12):
    """Request bounded, same-anchor gaps bracketed by accepted native observations."""
    present = np.isfinite(coordinates).all(axis=1)
    observed = [i for i, row in enumerate(camera) if accepted[i] and present[i] and row["rim"] is not None]
    requests = []
    for i, j in zip(observed, observed[1:]):
        if len(requests) >= budget:
            break
        first, last = camera[i], camera[j]
        dt = last["timestamp_s"] - first["timestamp_s"]
        if not .12 < dt <= .66 or present[i+1:j].any():
            continue
        if any(row["rim"] is None or row["anchor_id"] != first["anchor_id"] for row in camera[i:j+1]):
            continue
        u, above = _relative(coordinates[i], first["rim"])
        v, below = _relative(coordinates[j], last["rim"])
        if max(abs(u), abs(v)) <= .9 and -1.5 <= above < 0 <= below <= 1.25:
            requests.append(RimGap(i, j))
    return requests


@dataclass
class _RimCrop:
    anchor: str
    projection: np.ndarray
    radius: int
    images: dict
    inverse: dict

    @classmethod
    def from_row(cls, row):
        left, top, right, bottom = row["rim"]
        x, y = round((left + right)/2), round((top + bottom)/2)
        shift = np.array([[1., 0., 79-x], [0., 1., 70-y], [0., 0., 1.]])
        projection = shift @ np.linalg.inv(np.reshape(row["image_to_anchor"], (3, 3)))
        return cls(row["anchor_id"], projection, max(1, round((right-left)*.17)), {}, {})

    def add(self, index, image, row):
        transform = self.projection @ np.reshape(row["image_to_anchor"], (3, 3))
        warped = cv2.warpPerspective(image, transform, (158, 140), flags=cv2.INTER_LINEAR)
        self.images[index] = cv2.cvtColor(warped, cv2.COLOR_RGB2LAB).astype(np.float32)
        self.inverse[index] = np.linalg.inv(transform)

    def detect(self, index, times):
        if index not in self.images:
            return None
        samples = [image for i, image in self.images.items() if .29 <= abs(times[i]-times[index]) <= .87 and i%2 == 0]
        if len(samples) < 7:
            return None
        background = np.median(np.asarray(samples), axis=0)
        light, red, _ = cv2.split(self.images[index])
        chroma = np.maximum(red - 135, 0)
        foreground = np.maximum(red - background[:, :, 1], 0)
        darker = np.clip((background[:, :, 0] - light + 9)/20, .25, 1)
        side = 2*self.radius + 1
        response = cv2.GaussianBlur(np.minimum(chroma, foreground)*darker, (side, side), self.radius*.55)
        response[:22] = response[118:] = 0
        response[:, :17] = response[:, 141:] = 0
        _, score, _, (x, y) = cv2.minMaxLoc(response)
        if score < 8:
            return None
        u, v, weight = self.inverse[index] @ [x, y, 1.]
        return RimObservation(float(u/weight), float(v/weight), float(score))


def request_backfills(camera, coordinates, accepted, excluded, *, budget=12):
    """Look backward from an observed descent below the rim into an empty interval."""
    present = np.isfinite(coordinates).all(axis=1)
    times = np.array([row["timestamp_s"] for row in camera])
    last_present = -1
    requests = []
    for i, row in enumerate(camera):
        if len(requests) >= budget:
            break
        if not present[i]:
            continue
        start = max(last_present + 1, int(np.searchsorted(times, times[i] - .48)))
        last_present = i
        if start == i or not accepted[i] or row["rim"] is None or times[i] - times[start] <= .12:
            continue
        u, v = _relative(coordinates[i], row["rim"])
        if not (abs(u) <= .9 and .25 <= v <= 1.25):
            continue
        anchor = row["anchor_id"]
        indices = range(start, i)
        if set(indices) & excluded or any(camera[j]["rim"] is None or camera[j]["anchor_id"] != anchor for j in indices):
            continue
        for j in range(i+1, len(camera)):
            other = camera[j]
            if times[j] - times[i] > .30 or other["rim"] is None or other["anchor_id"] != anchor:
                break
            if not (accepted[j] and present[j]):
                continue
            x, y = _relative(coordinates[j], other["rim"])
            if abs(x) > .9 or y < 0:
                break
            if .18 <= y - v <= 1.5:
                requests.append(RimGap(start, i, one_sided=True))
                break
    return requests


def recover(video, camera, coordinates, accepted, *, backfill=False):
    """Use observed foreground pixels within requests. No request can trigger another."""
    requests = request_gaps(camera, coordinates, accepted)
    if backfill:
        excluded = {index for gap in requests for index in gap.missing()}
        requests.extend(request_backfills(camera, coordinates, accepted, excluded, budget=12-len(requests)))
    if not requests:
        return requests, {}
    times = np.array([row["timestamp_s"] for row in camera])
    crops = {gap: _RimCrop.from_row(camera[gap.after if gap.one_sided else gap.before]) for gap in requests}
    per_frame = defaultdict(list)
    for gap, crop in crops.items():
        first = np.searchsorted(times, times[gap.before] - .87)
        end = np.searchsorted(times, times[gap.after] + .87, side="right")
        for index in range(first, end):
            row = camera[index]
            if row["rim"] is not None and row["anchor_id"] == crop.anchor:
                per_frame[index].append(crop)
    first_id = camera[0]["frame_id"]
    targets = {first_id + index for index in per_frame}
    for frame in iter_frames(video, times[min(per_frame)], times[max(per_frame)] + 1e-7, frame_ids=targets):
        index = frame.frame_id - first_id
        if abs(frame.timestamp_s-times[index]) > 1e-6:
            raise ValueError("Rim foreground crop does not match the cached native timeline")
        image = np.asarray(frame.image)
        for crop in per_frame.pop(index):
            crop.add(index, image, camera[index])
    if per_frame:
        raise ValueError("Source video did not cover the requested rim foreground crops")
    recovered = {}
    for gap, crop in crops.items():
        for index in gap.missing():
            hit = crop.detect(index, times)
            if hit is not None:
                recovered[index] = hit
    return requests, recovered
