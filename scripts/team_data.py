"""Native team evaluation data. Ground truth is joined only for scoring."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from adapters.active_player import cues, decide
from adapters.base_tracker import Observation, decode_mask
from adapters.track_cache import read_tracks
from adapters.continuity import associate_players
from adapters.player_cues import MotionSupport
from adapters.player_motion import assignment
from adapters.player_recovery import iou
from adapters.video import VideoFrame
from configs import config
from identification.teams import clean_torsos
from identification.uniform_features import extract, swatch, region_box


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sources(manifest):
    clips = defaultdict(dict)
    for row in records(manifest):
        clip, fid = row["clip_id"], int(row["frame_id"])
        if fid in clips[clip]:
            raise ValueError("Duplicate frame")
        clips[clip][fid] = (float(row["timestamp_s"]), manifest.parent/row["image"],
                            bool(int(row["calibration"])))
    return clips


def proposals(clip, frames, indexed=None):
    for fid, (t, path, _) in sorted(frames.items()):
        with Image.open(path) as source:
            image = source.convert("RGB")
        if indexed is not None:
            yield VideoFrame(fid, t, image), indexed[clip, fid]
            continue
        raw = json.loads(path.with_suffix(".proposals.json").read_text())["tiles"]
        yield VideoFrame(fid, t, image), [
            Observation(clip, fid, t, "player", b[:4], "yolox", b[4]) for b in raw]


def load_rows(clips, specifications, oracle=None, tracks=None):
    indexed = defaultdict(list)
    if tracks:
        for obs in read_tracks(tracks):
            if obs.label == "player" and obs.frame_id in clips.get(obs.clip_id, {}):
                if obs.temp_track_id is None or obs.bbox_xyxy is None:
                    raise ValueError("Expected tracked player boxes")
                if abs(obs.timestamp_s-clips[obs.clip_id][obs.frame_id][0]) > .001:
                    raise ValueError("Track and native image timestamps differ")
                indexed[obs.clip_id, obs.frame_id].append(obs)
    rows, costs = [], defaultdict(float)
    for clip, frames in clips.items():
        motion = MotionSupport()
        stream = proposals(clip, frames, indexed) if tracks or oracle is not None else associate_players(proposals(clip, frames), appearance=True,
                                   person_score=config.PERSON_MIN_SCORE,
                                   kit_min_score=config.PERSON_MIN_SCORE)
        for frame, people in stream:
            fid, t = frame.frame_id, frame.timestamp_s
            if oracle is not None:
                people = [Observation(clip, fid, t, "player", r["box"], "manual",
                                      temp_track_id=r["subject"] or f"frame{fid}_{i}")
                          for i, r in enumerate(oracle[clip, fid]) if r["truth"] in ("A","B")]
            im = frame.image
            rgb = np.asarray(im)
            signals = cues(im, im.size, people, t, motion)
            start = perf_counter()
            baseline = dict(clean_torsos(im, people, im.size, range(len(people))))
            costs["baseline"] += perf_counter()-start
            for i, person in enumerate(people):
                box = person.bbox_xyxy
                values = {}
                for region, space in specifications:
                    start = perf_counter()
                    mask = decode_mask(person.mask_rle) if region == "masked" and person.mask_rle else None
                    values[region, space] = extract(rgb, box, region=region, space=space, mask=mask)
                    costs[region, space] += perf_counter()-start
                prob, active, why = decide(signals[i])
                rows.append(dict(clip_id=clip, frame_id=fid, timestamp_s=t,
                                 temp_track_id=person.temp_track_id, box=box,
                                 x1=box[0], y1=box[1], x2=box[2], y2=box[3],
                                 active=active, active_score=prob, active_reason=why,
                                 calibration=frames[fid][2], rgb=swatch(rgb,box),
                                 region=region_box(box), vectors=values,
                                 baseline=baseline.get(i), truth=None, subject=None))
    return rows, costs


def reference(path):
    labels = defaultdict(list)
    for row in records(path):
        row["box"] = tuple(float(row[k]) for k in ("x1","y1","x2","y2"))
        labels[row["clip_id"], int(row["frame_id"])].append(row)
    return labels


def annotate(rows, labels):
    groups = defaultdict(list)
    for row in rows:
        groups[row["clip_id"], row["frame_id"]].append(row)
    for key, refs in labels.items():
        for other in (False, True):
            actual = [r for r in refs if (r["truth"] == "NONPLAYER") == other]
            candidates = [r for r in groups[key] if r["truth"] is None]
            cost = [[1-iou(a["box"], b["box"]) for b in candidates] for a in actual]
            for i, j in assignment(cost, .5):
                for field in ("truth","subject","visibility","orientation","lighting","blur","uncertainty"):
                    candidates[j][field] = actual[i].get(field) or None
