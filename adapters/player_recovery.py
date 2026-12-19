"""Fill gaps in cached player observations. Low scores cannot create or renew tracks."""
from dataclasses import dataclass
from math import exp

import numpy as np

from adapters.player_motion import KalmanBox, appearance, assignment, distance, flow_box
from configs import player_recovery as cfg


def box(row):
    return [row[k] for k in ("x1","y1","x2","y2")]


def crop(image, bounds):
    x,y,r,b = map(round,bounds)
    return image[y:b,x:r]


def iou(a,b):
    shared = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return shared/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-shared)


@dataclass
class Track:
    anchor: dict
    bounds: list
    time: float
    motion: KalmanBox
    kit: tuple
    hits: int = 1


def recover(active, frame, base, full, region, previous, gray, image, mode, log):
    """Map unclaimed (K,5) proposals to unmatched tracks using frame PTS."""
    i,t = frame["frame_id"],frame["timestamp_s"]
    rows = [dict(p) for p in base]
    if mode=="baseline":
        return rows
    ids = {p["temp_track_id"] for p in rows}
    boxes = [box(p) for p in rows]
    visual = mode in ("hsv","orb","template","combined")
    for pid,track in list(active.items()):
        if pid in frame.get("excluded",()):
            log.append((i,pid,"TERMINATED","role exclusion"))
            del active[pid]
            continue
        if t-track.anchor["timestamp_s"]>cfg.MAX_AGE:
            log.append((i,pid,"TERMINATED","anchor expired"))
            del active[pid]
    for p,b in zip(rows,boxes):
        pid = p["temp_track_id"]
        kit = appearance(crop(image,b)) if visual else None
        track = active.get(pid)
        if not track or iou(track.bounds,b)<.1:
            active[pid] = Track(p,b,t,KalmanBox(b,t),kit)
        else:
            track.motion.predict(t)
            track.motion.update(b)
            track.anchor,track.bounds,track.time,track.kit = p,b,t,kit
            track.hits += 1
        p["state"] = "CONFIRMED" if active[pid].hits>=cfg.MIN_HITS else "TENTATIVE"
    missing = []
    for pid,track in active.items():
        if pid in ids:
            continue
        forecast = track.motion.predict(t)
        if track.hits>=cfg.MIN_HITS:
            missing.append((pid,track,forecast))
    if not missing:
        return rows

    def overlaps(b):
        return any(iou(b,a)>cfg.OVERLAP for a in boxes)

    pool = []
    sources = []
    if mode in ("regional","hsv","template","orb","combined","sam"):
        sources.append(("sam" if mode=="sam" else "regional",region,cfg.REGIONAL))
    if mode not in ("regional","flow","predict","sam"):
        sources.append(("low_score",full,cfg.WEAK))
    for name,proposals,floor in sources:
        for p in proposals:
            if p[4]>=floor and not overlaps(p) and not any(iou(p,q)>.55 for q,_ in pool):
                pool.append((p,name))
    costs = np.full((len(missing),len(pool)),2.)
    for j,(_,track,pred) in enumerate(missing):
        for k,(p,source) in enumerate(pool):
            use_motion = mode not in ("weak","hungarian","regional","sam")
            overlap = iou(pred if use_motion else track.bounds,p)
            if overlap<.25:
                continue
            cost = 1-overlap
            if use_motion:
                innovation = track.motion.mahalanobis(p[:4])
                if innovation>cfg.GATE:
                    continue
                cost = .8*cost+.2*innovation/cfg.GATE
            if visual:
                look = appearance(crop(image,p[:4]))
                diff = distance(track.kit,look,"hsv" if mode=="combined" else mode)
                if diff>.75:
                    continue
                cost = .7*cost+.3*diff
            costs[j,k] = cost
    if mode=="weak":
        matches = {}
        for j,values in enumerate(costs):
            options = [(v,k) for k,v in enumerate(values) if v<=cfg.LIMIT and k not in matches.values()]
            if options:
                matches[j] = min(options)[1]
    else:
        matches = dict(assignment(costs,cfg.LIMIT)) if pool else {}
    reserved = {r["player_id"].split("-")[0] for r in rows}
    for j,(pid,track,pred) in enumerate(missing):
        anchor = track.anchor
        age = t-anchor["timestamp_s"]
        b = cost = None
        if j in matches:
            k = matches[j]
            proposal,reason = pool[k]
            b,confidence = proposal[:4],proposal[4]
            cost = float(costs[j,k])
            kind = "RECOVERED"
        elif mode in ("combined","flow") and previous is not None and t-track.time < .05:
            b,q = flow_box(previous,gray,track.bounds)
            if b is not None and visual and distance(track.kit,appearance(crop(image,b)))>.69:
                b = None
            confidence = q*exp(-age/cfg.MAX_AGE)
            kind,reason = "PROPAGATED","forward/backward flow"
        elif mode=="predict" and age<=cfg.MAX_FORECAST:
            if min(pred)>=0 and pred[2]<=gray.shape[1] and pred[3]<=gray.shape[0]:
                b = pred
            confidence = exp(-age/cfg.MAX_FORECAST)
            kind,reason = "PREDICTED","short forecast"
        key = anchor["player_id"].split("-")[0]
        if b is None or overlaps(b) or key in reserved:
            log.append((i,pid,"LOST","no evidence" if b is None else "duplicate or overlap"))
            continue
        reserved.add(key)
        if kind=="RECOVERED":
            track.motion.update(b)
        track.bounds,track.time = b,t
        boxes.append(b)
        rows.append(dict(anchor,frame_id=i,timestamp_s=t,x1=b[0],y1=b[1],x2=b[2],y2=b[3],
                         confidence=confidence,provenance=kind,original_id=None,original_box=None,
                         reason=reason,association_cost=cost,state=kind if kind=="RECOVERED" else "OCCLUDED"))
    return rows
