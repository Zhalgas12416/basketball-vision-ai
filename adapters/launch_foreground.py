"""Recover visible launch pixels using a bounded search before observed flight."""

from collections import defaultdict

import cv2
import numpy as np

from adapters.video import iter_frames


def _project(matrix, point):
    p = matrix @ [*point, 1.]
    return p[:2]/p[2]


def _fit(observed, matrices):
    first = observed[0]
    times = np.asarray([row["timestamp_s"]-first["timestamp_s"] for row in observed])
    points = np.asarray([_project(matrices[row["frame_id"]], (row["raw_u"], row["raw_v"])) for row in observed])
    x = np.polynomial.polynomial.polyfit(times, points[:,0], 1)
    y = np.polynomial.polynomial.polyfit(times, points[:,1], 2)
    fit = np.column_stack((np.polynomial.polynomial.polyval(times,x), np.polynomial.polynomial.polyval(times,y)))
    errors = np.linalg.norm(points-fit, axis=1)
    if y[2] <= 0 or np.median(errors) > 12 or max(errors) > 22:
        return None
    return first, x, y


def _forecast(shot, balls, geometry, matrices):
    end = shot["timestamp_s"]
    observed = [row for row in balls if row["accepted"] and end-1.6 <= row["timestamp_s"] < end
                and row["frame_id"] in matrices]
    split = 0
    for i, (first, second) in enumerate(zip(observed, observed[1:]), 1):
        if (second["timestamp_s"]-first["timestamp_s"] > .45
                or geometry[first["frame_id"]]["anchor_id"] != geometry[second["frame_id"]]["anchor_id"]):
            split = i
    observed = observed[split:]
    if len(observed) < 5:
        return None
    return _fit(observed, matrices)


def _interior_forecast(shot, balls, geometry, matrices):
    """Request a short apex occlusion only when measured flight brackets it."""
    above = next((row for row in shot["evidence"] if row["kind"] == "last_observed_above_rim"), None)
    if above is None:
        return None
    observed = [row for row in balls if row["accepted"] and row["frame_id"] in matrices
                and shot["timestamp_s"]-1.6 <= row["timestamp_s"] <= above["timestamp_s"]]
    for i, (before, after) in enumerate(zip(observed, observed[1:])):
        start, end = before["timestamp_s"], after["timestamp_s"]
        if not .45 < end-start <= .66:
            continue
        anchor = geometry[before["frame_id"]]["anchor_id"]
        left = [row for row in observed[:i+1] if start-row["timestamp_s"] <= .22
                and geometry[row["frame_id"]]["anchor_id"] == anchor]
        right = [row for row in observed[i+1:] if row["timestamp_s"]-end <= .14
                 and geometry[row["frame_id"]]["anchor_id"] == anchor]
        if len(left) < 3 or len(right) < 3 or any(
                row["raw_u"] is not None or geometry[row["frame_id"]]["anchor_id"] != anchor
                for row in balls if start < row["timestamp_s"] < end):
            continue
        forecast = _fit([*left, *right], matrices)
        if forecast is not None:
            origin, _, y = forecast
            apex = origin["timestamp_s"] - y[1]/(2*y[2])
            if start < apex < end:
                return forecast, (start, end)
    return None


def _detection(image, background):
    light, red, _ = cv2.split(image)
    chroma = np.maximum(red-135, 0)
    foreground = np.maximum(red-background[:,:,1], 0)
    darker = np.clip((background[:,:,0]-light+9)/20, .25, 1)
    response = cv2.GaussianBlur(np.minimum(chroma, foreground)*darker, (17,17), 4.5)
    yy, xx = np.ogrid[-44:44,-44:44]
    search = (xx**2+yy**2 <= 27**2).astype("uint8")
    _, score, _, (u, v) = cv2.minMaxLoc(response, mask=search)
    return u, v, float(score)


def recover_launches(video, camera, balls, shots, *, budget=12):
    """Return only foreground measurements, never forecasts, on originally empty frames."""
    geometry = {row["frame_id"]:row for row in camera}
    original = {row["frame_id"]:row for row in balls}
    matrices = {fid:np.reshape(row["image_to_anchor"], (3,3)) for fid,row in geometry.items()
                if row["image_to_anchor"] is not None}
    requested, settings = defaultdict(list), {}
    for shot in shots:
        if len(settings) >= budget:
            break
        forecast = _forecast(shot, balls, geometry, matrices)
        interior = _interior_forecast(shot, balls, geometry, matrices)
        windows = []
        if forecast is not None:
            end = forecast[0]["timestamp_s"]
            windows.append((forecast, (end-.55, end)))
        if interior is not None:
            windows.append(interior)
        if not windows:
            continue
        anchor = geometry[windows[0][0][0]["frame_id"]]["anchor_id"]
        search = {}
        for (first, x, y), (start, end) in windows:
            for fid,row in geometry.items():
                time = row["timestamp_s"]
                if start <= time < end and fid in matrices and row["anchor_id"] == anchor and original[fid]["raw_u"] is None:
                    dt = time-first["timestamp_s"]
                    search[fid] = [np.polynomial.polynomial.polyval(dt, params) for params in (x,y)]
        search = dict(sorted(search.items()))
        if not search:
            continue
        points = np.asarray(list(search.values()))
        low, high = np.floor(points.min(axis=0)-49), np.ceil(points.max(axis=0)+49)
        size = tuple((high-low).astype(int))
        if max(size) > 560:
            continue
        shift = np.array([[1.,0.,-low[0]], [0.,1.,-low[1]], [0.,0.,1.]])
        key = shot["start_frame_id"]
        settings[key] = search, low, size, shift
        start, end = (geometry[fid]["timestamp_s"] for fid in (min(search), max(search)))
        for fid,row in geometry.items():
            if (start-.75 <= row["timestamp_s"] <= end+.75 and fid in matrices and row["anchor_id"] == anchor
                    and (fid in search or fid%2 == 0)):
                requested[fid].append(key)
    if not requested:
        return {}

    images = defaultdict(dict)
    start, end = (geometry[fid]["timestamp_s"] for fid in (min(requested), max(requested)))
    seen = set()
    for frame in iter_frames(video, start, end+1e-7, frame_ids=requested):
        fid = frame.frame_id
        if abs(frame.timestamp_s-geometry[fid]["timestamp_s"]) > 1e-6:
            raise ValueError("Launch crop differs from the native camera timestamp")
        seen.add(fid)
        rgb = np.asarray(frame.image)
        for key in requested[fid]:
            _, _, size, shift = settings[key]
            patch = cv2.warpPerspective(rgb, shift @ matrices[fid], size, flags=cv2.INTER_LINEAR)
            images[key][fid] = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype(np.float32)
    if seen != requested.keys():
        raise ValueError("Source does not cover all launch crop requests")

    recovered = {}
    for key,(search, low, _, shift) in settings.items():
        observations = []
        for fid,point in search.items():
            cx, cy = map(round, point-low)
            x, y = cx-44, cy-44
            image = images[key][fid][y:y+88,x:x+88]
            time = geometry[fid]["timestamp_s"]
            samples = [img[y:y+88,x:x+88] for i,img in images[key].items()
                       if .29 <= abs(geometry[i]["timestamp_s"]-time) <= .75]
            if len(samples) < 7:
                continue
            u, v, score = _detection(image, np.median(np.asarray(samples), axis=0))
            if score < 8:
                continue
            xy = _project(np.linalg.inv(shift @ matrices[fid]), [x+u,y+v])
            observations.append(dict(frame_id=fid, timestamp_s=time, raw_u=float(xy[0]), raw_v=float(xy[1]),
                                     accepted=True, foreground_score=score))
        recovered[key] = observations
    return recovered
