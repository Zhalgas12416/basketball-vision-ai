"""Partial-reference player scoring and paired replays of the unchanged control FSM.

Unmarked people are unscored. Global precision, HOTA, MOTA and IDF1 require
exhaustive annotations. Delay means cover successful events with source times.
"""
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq

from adapters.player_motion import assignment
from adapters.base_tracker import Observation
from scripts.timeline_run import calibration, controls, join, records, write_csv


def _jersey(pid):
    found = re.fullmatch(r"([AB]#[0-9]{1,2})(?:-[0-9]+)?", pid or "")
    return found[1] if found else None


def _box(row):
    box = tuple(float(row[k]) for k in ("x1", "y1", "x2", "y2"))
    if not all(map(np.isfinite, box)) or box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("Invalid xyxy box")
    return box


def _iou(a, b):
    overlap = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return overlap/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-overlap)


def _mean(values):
    return sum(values)/len(values) if values else None


def score(rows, truth):
    """Assign one-to-one by IoU >= .5 before using proposed identities."""
    refs, tracks, history = defaultdict(list), defaultdict(list), defaultdict(list)
    times = {}
    counts = Counter()
    overlaps, vis = [], defaultdict(list)
    delays = defaultdict(list)
    for item in truth:
        refs[int(item["frame_id"])].append(item)
    for row in rows:
        fid = row["frame_id"]
        tracks[fid].append(row)
        if fid in times and abs(times[fid]-row["timestamp_s"])>1e-6:
            raise ValueError("Frame has inconsistent timestamps")
        times[fid] = row["timestamp_s"]
    for fid in sorted(refs):
        actual, predictions = refs[fid], tracks[fid]
        if len({r["subject"] for r in actual}) != len(actual):
            raise ValueError("Duplicate reference person")
        ids = [_jersey(r["player_id"]) for r in predictions if _jersey(r["player_id"])]
        counts["simultaneous_aliases"] += len(ids)-len(set(ids))
        a, b = list(map(_box,actual)), list(map(_box,predictions))
        iou = np.array([[_iou(x,y) for y in b] for x in a])
        pairs = dict(assignment(1-iou,.5))
        for i, ref in enumerate(actual):
            row = predictions[pairs[i]] if i in pairs else None
            vis[ref.get("visibility")].append(int(row is not None))
            known = bool(ref.get("team") and ref.get("number") not in (None,""))
            counts["labelled_jersey"] += int(known)
            exact = False
            if row:
                overlaps.append(float(iou[i,pairs[i]]))
                counts[row["provenance"].lower()] += 1
                if known:
                    jersey = _jersey(row["player_id"])
                    exact = jersey == f"{ref['team']}#{ref['number']}"
                    counts["exact" if exact else "wrong" if jersey else "unknown"] += 1
            history[ref["subject"]].append((fid,row,exact))
    for segment in history.values():
        previous = None
        for fid,row,exact in segment:
            if previous is None or fid != previous+1:
                start, last, gap, identified, streak = fid, None, None, False, 0
                counts["intervals"] += 1
            previous = fid
            if row is None:
                if last is not None and gap is None:
                    gap = fid
                    counts["gaps"] += 1
                streak = 0
                continue
            current = row["temp_track_id"]
            if current != last:
                counts["switches"] += int(last is not None)
                streak = 0
            if gap is not None:
                counts["fragments"] += 1
                delays["recovery_frames"].append(fid-gap)
                if gap in times:
                    delays["recovery_s"].append(times[fid]-times[gap])
                gap = None
            if exact and not identified:
                identified = True
                counts["identified_intervals"] += 1
                delays["identity_frames"].append(fid-start)
                if start in times:
                    delays["identity_s"].append(times[fid]-times[start])
            last = current
            streak += 1
            counts["longest_streak"] = max(counts["longest_streak"],streak)
    n = sum(map(len,refs.values()))
    result = {k:counts[k] for k in ("detected","recovered","predicted","propagated","labelled_jersey",
                                    "exact","wrong","unknown","simultaneous_aliases","switches",
                                    "fragments","longest_streak","intervals","identified_intervals","gaps")}
    result.update(n=n, matched=len(overlaps), missing=n-len(overlaps),
                  coverage=len(overlaps)/n if n else None, mean_iou=_mean(overlaps),
                  identity_delay_s=_mean(delays["identity_s"]),
                  identity_delay_frames=_mean(delays["identity_frames"]),
                  recovery_delay_s=_mean(delays["recovery_s"]),
                  recovery_delay_frames=_mean(delays["recovery_frames"]))
    for key in ("visible","partial","occluded"):
        result[key+"_coverage"] = _mean(vis[key])
    return result


def _replay(stream, oracle, sequence, balls, teams, groups, labels, refs, baseline):
    frames, measurements, matches = [], [], {}
    teams = teams.copy()
    for (people, ball), cached in zip(sequence, balls, strict=True):
        fid = ball.frame_id
        if (cached["frame_id"] != fid or cached["clip_id"] != ball.clip_id
                or abs(cached["timestamp_s"]-ball.timestamp_s)>1e-6):
            raise ValueError("Mismatched ball timeline")
        label = labels.get(fid, {})
        subject = label.get("subject")
        ref = refs.get((fid,subject))
        players = {p.temp_track_id:p.bbox_xyxy for p in people if p.label=="player"}
        if stream != "original":
            players = {}
            for row in groups[fid]:
                if abs(row["timestamp_s"]-ball.timestamp_s)>1e-6:
                    raise ValueError("Mismatched player timestamp")
                pid = row.get("live_id", row["player_id"]) if stream=="online" else row["player_id"]
                if not pid or pid in players:
                    raise ValueError("Duplicate or empty player ID")
                players[pid] = _box(row)
                teams[pid] = row["team"]
        if ref and "player" in oracle:
            players = {pid:box for pid,box in players.items() if _iou(ref,box)<.5}
            players[subject] = ref
            teams[subject] = label["team"]
        if ref and players:
            overlap, pid = max((_iou(ref,box),pid) for pid,box in players.items())
            if overlap>=.5:
                if oracle=="identity" and subject not in players:
                    players[subject] = players.pop(pid)
                    teams[subject] = label["team"]
                    pid = subject
                matches[fid] = pid
        combined = [p for p in people if p.label=="referee"]
        combined.extend(Observation(ball.clip_id,fid,ball.timestamp_s,"player",box,"manual",temp_track_id=pid)
                        for pid,box in players.items())
        if "ball" in oracle and label.get("u") and label.get("v"):
            u, v = float(label["u"]),float(label["v"])
            cached = dict(cached,u=u,v=v,raw_u=u,raw_v=v,cov_uu=0.,cov_vv=0.,accepted=True)
            ball = replace(ball,source="manual",bbox_xyxy=(u-1,v-1,u+1,v+1))
        frames.append((combined,ball))
        measurements.append(cached)
    counts = Counter()
    first = None
    for state, measurement in zip(controls(frames,measurements,teams),measurements,strict=True):
        fid = state["frame_id"]
        if stream=="original" and oracle=="none" and any(
                state[k]!=baseline[fid][k] for k in ("state","controller")):
            raise ValueError(f"Original control FSM changed at {fid}")
        label = labels.get(fid)
        if not label or label["state"]=="UNKNOWN":
            continue
        counts["scored"] += 1
        active = state["state"]=="PLAYER_CONTROL"
        if label["state"]!="CONTROL":
            counts["false_control"] += int(active)
            continue
        counts["labelled"] += 1
        counts["measured_ball"] += int(measurement["accepted"])
        counts["matched_box"] += int(fid in matches)
        counts["grace"] += int(state["state"]=="CONTROL_GRACE")
        if active:
            counts["confirmed"] += 1
            if fid not in matches:
                counts["unmatched"] += 1
            elif matches[fid]!=state["controller"]:
                counts["different_track"] += 1
            else:
                first = first if first is not None else fid
                counts["correct_physical"] += 1
                counts["correct_jersey"] += int(_jersey(state["controller"])==label["subject"])
    return dict(stream=stream,oracle=oracle,first_correct=first,
                **{k:counts[k] for k in ("scored","labelled","measured_ball","matched_box",
                                          "confirmed","correct_physical","correct_jersey",
                                          "different_track","unmatched","grace","false_control")})


def impact(out, rows, truth, *, run=Path("runs/unified_03"), annotations=Path("data/annotations")):
    """Control FSM replay on identical unmodified ball data, with separate diagnostic oracles."""
    spec = json.loads((run/"trajectory_metrics.json").read_text())
    player_run = run.parent/spec["players"]
    seq, _, teams = join(player_run,run.parent/spec["source"],calibration(player_run),
                         annotations/(spec["clip_id"]+"_roles.csv"))
    balls = pq.read_table(run/"ball_trajectory.parquet").to_pylist()
    baseline = {r["frame_id"]:r for r in pq.read_table(run/"timeline.parquet").to_pylist()}
    labels = {}
    for item in records(annotations/(spec["clip_id"]+"_possession.csv")):
        fid = int(item["frame_id"])
        if fid<spec["split"]:
            continue
        if item["clip_id"]!=spec["clip_id"] or fid not in baseline or fid in labels:
            raise ValueError("Unpaired reference labels")
        labels[fid] = item
    refs = {(int(r["frame_id"]),r["subject"]):_box(r) for r in truth}
    groups = defaultdict(list)
    for row in rows:
        if row["frame_id"] not in baseline or row.get("clip_id",spec["clip_id"])!=spec["clip_id"]:
            raise ValueError("Mismatched clip or frame")
        groups[row["frame_id"]].append(row)
    report = [_replay(stream,oracle,seq,balls,teams,groups,labels,refs,baseline)
              for oracle in ("none","ball","player","ball_player","identity")
              for stream in ("original","improved","online") if stream!="online" or oracle=="none"]
    write_csv(out/"possession_impact.csv",report)
    return report
