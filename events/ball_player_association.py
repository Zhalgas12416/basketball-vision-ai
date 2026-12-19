"""Frame-local evidence. Only native image coordinates are compared."""
from collections import defaultdict
from math import hypot, sqrt
from time import perf_counter

import cv2
import numpy as np

from configs import possession as c


def silhouette(image, box, u, v):
    """One GrabCut iteration on a padded small ROI. Extremities are wrist proxies."""
    x, y, r, b = map(int, box)
    pad = max(2, (r-x)//6)
    l, t = max(0, x-pad), max(0, y-pad)
    roi = image[t:b+pad, l:r+pad]
    if min(roi.shape[:2]) < 8:
        return {}
    small = cv2.resize(roi, (48, 80), interpolation=cv2.INTER_AREA)
    mask = np.zeros((80, 48), np.uint8)
    cv2.setRNGSeed(0)
    cv2.grabCut(small, mask, (4, 4, 40, 72), None, None, 1, cv2.GC_INIT_WITH_RECT)
    fg = mask & 1
    rows, cols = np.where(fg - cv2.erode(fg, np.ones((3, 3), np.uint8)))
    if not len(rows):
        return {}
    xs = l + (cols+.5)*roi.shape[1]/48
    ys = t + (rows+.5)*roi.shape[0]/80
    h = b-y
    result = dict(boundary=float(np.hypot(xs-u, ys-v).min())/h)
    band = np.flatnonzero((ys > y+.23*h) & (ys < y+.66*h))
    if len(band):
        ends = [band[xs[band].argmin()], band[xs[band].argmax()]]
        for k, j in enumerate(ends):
            result[f"wx{k}"], result[f"wy{k}"] = float(xs[j]), float(ys[j])
        result["wrist"] = min(hypot(xs[j]-u, ys[j]-v) for j in ends)/h
    return result


def sources(path, frames):
    import av
    with av.open(str(path)) as src:
        stream = src.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        for i, frame in enumerate(src.decode(stream)):
            if i == 0:
                origin = frame.time
            j = i-frames[0]["frame_id"]
            if j < 0:
                continue
            if j == len(frames):
                break
            row = frames[j]
            if (row["frame_id"] != i or abs(frame.time-origin-row["timestamp_s"]) > 1e-6
                    or [frame.width, frame.height] != row["size"]):
                raise ValueError("Source alignment mismatch")
            yield frame.to_ndarray(format="bgr24")


def visual(path, frames, split=None):
    """Local diagnostics keyed by actual observations. No annotation input."""
    previous = None
    seeds = {}
    patches = {}
    masks = {}
    times = defaultdict(float)
    for image, f in zip(sources(path, frames), frames, strict=True):
        if f["frame_id"] == split:
            patches.clear()
            seeds.clear()
            previous = None
        start = perf_counter()
        previous, seeds = optical(image, f, previous, seeds)
        times["flow_s"] += perf_counter()-start
        now = f["timestamp_s"]
        f["patch"] = {}
        seen = {p["id"] for p in f["people"]}
        start = perf_counter()
        for pid, (stamp, x, y, patch) in list(patches.items()):
            if now-stamp > c.PATCH_S:
                del patches[pid]
            elif pid not in seen:
                h, w = patch.shape
                region = image[max(0,y-40):y+h+40, max(0,x-40):x+w+40]
                m = cv2.matchTemplate(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY),
                                      patch, cv2.TM_CCOEFF_NORMED)
                f["patch"][pid] = float(m.max())
        for p in f["people"]:
            x, y, r, b = map(int, p["box"])
            patch = image[y:y+int(.50*(b-y)), x:r]
            if min(patch.shape[:2]) > 10:
                gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
                if gray.std() > 8:
                    patches[p["id"]] = now, x, y, gray
        times["patch_s"] += perf_counter()-start
        if f["u"] is None:
            continue
        for p in f["people"]:
            x, y, r, b = p["box"]
            if hypot(f["u"]-(x+r)/2, f["v"]-y-.36*(b-y)) > .9*(b-y):
                continue
            key = (f["frame_id"], p["id"])
            start = perf_counter()
            masks[key] = silhouette(image, p["box"], f["u"], f["v"])
            times["segmentation_s"] += perf_counter()-start
    return masks, dict(times)


def features(frames, masks=None):
    hist = defaultdict(list)
    for f in frames:
        f["features"] = []
        t, u, v = f["timestamp_s"], f["u"], f["v"]
        if u is None:
            continue
        for p in f["people"]:
            a, b, r, d = p["box"]
            h = d-b
            x, y = (a+r)/2, b+.36*h
            dist = hypot(u-x, v-y)
            chest = dist/h
            box = hypot(max(a-u, 0, u-r), max(b-v, 0, v-d))/h
            hand = min(hypot(u-z, v-(b+.46*h)) for z in (a, r))/h
            sigma = sqrt(max(f["cov_uu"] or 0, f["cov_vv"] or 0))
            row = dict(id=p["id"], team=p["team"], official=p["official"], temp=p["temp"], bounds=p["box"], height=h, dx=(u-x)/h, dy=(v-y)/h, chest=chest,
                       box=box+.35*chest, hand=hand, fixed_px=dist/250,
                       uncertainty=chest+2*sigma/h, sigma=sigma)
            row.update((masks or {}).get((f["frame_id"], p["id"]), {}))
            history = hist[p["id"]]
            if history and t-history[-1][0] > c.MAX_STEP:
                history.clear()
            step = [t, x, y, u, v, chest, None, None]
            if history:
                last = history[-1]
                dt = t-last[0]
                vx, vy = (x-last[1])/dt, (y-last[2])/dt
                bu, bv = (u-last[3])/dt, (v-last[4])/dt
                rx, ry = bu-vx, bv-vy
                step[6:] = rx, ry
                row["relative_speed"] = hypot(rx, ry)/h
                row["velocity"] = chest+.04*min(3, row["relative_speed"])
                row["separation"] = chest+.04*min(3, abs(chest-last[5])/dt)
                row["proximity"] = .6*chest+.4*sum(z[5] for z in history)/len(history)
                norm = hypot(vx, vy)*hypot(bu, bv)
                if norm > 1:
                    row["direction"] = chest+.05*(1-(vx*bu+vy*bv)/norm)
                if last[6] is not None:
                    delta = (t-history[-2][0])/2
                    row["relative_acceleration"] = hypot(rx-last[6], ry-last[7])/(delta*h)
                    row["acceleration"] = chest+.001*min(100, row["relative_acceleration"])
                if len(history) >= 4:
                    # Pearson correlation of centred 2D positions over a short window.
                    a1 = np.array([z[1:5] for z in history+[step]])
                    a1 -= a1.mean(0)
                    denom = np.linalg.norm(a1[:, :2])*np.linalg.norm(a1[:, 2:])
                    if denom:
                        row["correlation"] = chest+.05*(1-float((a1[:, :2]*a1[:, 2:]).sum())/denom)
            history.append(step)
            del history[:-6]
            f["features"].append(row)
    return frames


def ranked(f, feature):
    def cost(p):
        if feature in ("boundary", "wrist"):
            return p.get(feature, c.MAX_COST)
        return p.get(feature, p["chest"])
    return sorted(((cost(p), p["id"], p) for p in f["features"]), key=lambda z: z[:2])

def follow(gray, previous, seeds):
    """Bidirectional Lucas-Kanade tracks. No coordinate is inserted into the ball cache."""
    if previous is None or not seeds:
        return {}
    points = np.concatenate([v[0] for v in seeds.values()]).reshape(-1,1,2)
    params = dict(winSize=(21,21),maxLevel=2)
    nxt, ok, err = cv2.calcOpticalFlowPyrLK(previous,gray,points,None,**params)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(gray,previous,nxt,None,**params)
    good = ((ok[:,0]>0) & (valid[:,0]>0) & (err[:,0]<25) &
            (np.linalg.norm(back-points,axis=2)[:,0]<1.5))
    updated = {}
    i = 0
    for key,(pts, stamp, h) in seeds.items():
        sub = slice(i,i+len(pts))
        i += len(pts)
        live = nxt[sub][good[sub]].reshape(-1,2)
        if len(live)>=5:
            updated[key] = live,stamp,h
    return updated


def optical(image, f, previous, seeds):
    """Use measured anchors only. Support expires on time, separation or point loss."""
    offsets = np.array([(x,y) for x in (-1,0,1) for y in (-1,0,1)],np.float32)
    t = f["timestamp_s"]
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    seeds = follow(gray, previous, seeds)
    f["flow"] = {}
    if f["accepted"]:
        seeds[None] = offsets*9+[np.float32(f["u"]),np.float32(f["v"])],t,0
        for p in f["people"]:
            a,b,r,d = p["box"]
            h = d-b
            center = np.array([(a+r)/2,b+.36*h],np.float32)
            if not p["official"] and hypot(f["u"]-center[0],f["v"]-center[1]) <= c.RELEASE*h:
                seeds[p["id"]] = offsets*(.07*h)+center,t,h
    seeds = {k:v for k,v in seeds.items() if t-v[1]<=c.PATCH_S}
    if None in seeds:
        ball = np.median(seeds[None][0],axis=0)
        for pid,(points,stamp,h) in seeds.items():
            if pid is not None:
                dist = float(np.linalg.norm(ball-np.median(points,axis=0)))/h
                if dist <= c.RELEASE:
                    f["flow"][pid] = dist
    return gray, seeds
