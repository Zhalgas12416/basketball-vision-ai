"""Local sampled-frame team review. All coordinates enter as native pixels."""
from collections import defaultdict
from pathlib import Path

import av
import cv2
import numpy as np


BG, INK, MUTED = (35, 24, 16), (246, 245, 240), (187, 169, 148)
GRID, RED = (79, 60, 45), (96, 92, 255)
COLORS = {"A": (180, 224, 59), "B": (68, 174, 255), "UNKNOWN": MUTED,
          "AMBIGUOUS": (244, 163, 207), "NONPLAYER": (130, 122, 116)}


def _text(canvas, x, y, label, color=INK, scale=.56):
    cv2.putText(canvas, str(label), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _percent(value):
    return "-" if value is None else f"{value:.0%}"


def _save(path, canvas):
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"Could not write {path}")


def _frame(source, clip, fid, group):
    image = cv2.imread(str(source))
    if image is None:
        raise ValueError(f"Unreadable reference frame {source}")
    h, w = image.shape[:2]
    scale = min(1440/w, 888/h)
    width, height = round(w*scale), round(h*scale)
    canvas = np.full((1080, 1920, 3), BG, np.uint8)
    dx, dy = 20+(1440-width)//2, 85+(888-height)//2
    canvas[dy:dy+height, dx:dx+width] = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    _text(canvas, 26, 52, f"TEAM REVIEW   /   {clip}     Frame {fid}     {group[0]['timestamp_s']:.3f} s",
          INK, .86)
    _text(canvas, 1100, 50, "SAMPLED STILLS   /   1 s each", MUTED, .62)
    _text(canvas, 26, 78, f"Prototype version {group[0].get('version', '-')}    /    {len(group)} observations", MUTED, .52)
    _text(canvas, 1480, 49, "ID      KIT     TEAM   CONF.   ACTIVE   REF.", INK, .52)
    for i, row in enumerate(group):
        team = row["team"]
        color = COLORS[team]
        truth = row.get("truth")
        mismatch = truth and truth != team
        pen = RED if mismatch else color
        x, y, r, b = (row[k] for k in ("x1", "y1", "x2", "y2"))
        x, y, r, b = np.rint(np.array([x,y,r,b])*scale).astype(int) + [dx,dy,dx,dy]
        cv2.rectangle(canvas, (x,y), (r,b), pen, 2 if row["active"] else 1)
        if row.get("region") is not None:
            l,t,u,v = np.rint(np.array(row["region"])*scale).astype(int) + [dx,dy,dx,dy]
            cv2.rectangle(canvas, (l,t), (u,v), INK, 1)
        tid = str(row["temp_track_id"])
        cv2.rectangle(canvas, (x,y-18), (x+47,y), BG, -1)
        _text(canvas, x+2, y-4, tid, pen, .43)
        if i >= 34:
            continue
        line = 86+27*i
        _text(canvas, 1480, line, tid, pen, .47)
        if row.get("rgb") is not None:
            cv2.rectangle(canvas, (1546,line-13), (1574,line), tuple(map(int,row["rgb"][::-1])), -1)
        _text(canvas, 1592, line, team[:4], color, .48)
        _text(canvas, 1662, line, _percent(row["confidence"]), color, .48)
        _text(canvas, 1747, line, "YES" if row["active"] else "NO", MUTED, .48)
        _text(canvas, 1840, line, str(truth or "-")[:4], RED if mismatch else INK, .48)
    _text(canvas, 25, 1026, "A", COLORS["A"], .8)
    _text(canvas, 68, 1026, "B", COLORS["B"], .8)
    _text(canvas, 120, 1026, "White rectangle = sampled region", INK, .62)
    _text(canvas, 510, 1026, "Red = reference disagreement or abstention", RED, .62)
    _text(canvas, 1030, 1026, "AMBI = ambiguous    UNKN = unknown    NONP = nonplayer    - = unlabelled", MUTED, .54)
    if len(group) > 34:
        _text(canvas, 1480, 1000, f"{len(group)-34} more boxes in timeline", MUTED)
    return canvas


def _scatter(canvas, origin, title, axes, points, bounds=None):
    x, y = origin
    width, height = 400, 238
    _text(canvas, x-46, y-25, title, INK, .66)
    if not points:
        _text(canvas, x+15, y+75, "Insufficient observations", MUTED)
        return
    xy = np.array([[px,py] for px,py,*_ in points], dtype=float)
    lo, hi = (xy.min(axis=0), xy.max(axis=0)) if bounds is None else np.asarray(bounds)
    hi = np.where(hi > lo, hi, lo+1.)
    for k in range(5):
        u, v = x+k*width//4, y+k*height//4
        cv2.line(canvas, (u,y), (u,y+height), GRID)
        cv2.line(canvas, (x,v), (x+width,v), GRID)
    for k in [0,1]:
        _text(canvas, x-28+k*width, y+height+22, f"{[lo,hi][k][0]:.3g}", MUTED, .45)
        _text(canvas, x-58, y+(1-k)*height+5, f"{[lo,hi][k][1]:.3g}", MUTED, .45)
    _text(canvas, x+68, y+height+39, axes, MUTED, .47)
    for (tx,ty), (_,_,col,label) in zip((xy-lo)/(hi-lo), points):
        u,v = x+round(tx*width), y+round((1-ty)*height)
        cv2.circle(canvas, (u,v), 4, col, -1, cv2.LINE_AA)
        if label:
            _text(canvas, u+4, v-4, label, INK, .4)


def _clip_plots(clip, rows):
    page = np.full((1190, 1600, 3), BG, np.uint8)
    _text(page, 25, 48, f"UNIFORM ANALYSIS   /   {clip}", INK, .92)
    for i, (label,col) in enumerate(COLORS.items()):
        _text(page, 770+i*158, 47, label, col)
    samples = [r for r in rows if r.get("rgb") is not None]
    if samples:
        rgb = np.array([r["rgb"] for r in samples], np.uint8).reshape(-1,1,3)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).reshape(-1,3)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1,3).astype(float)-[0,128,128]
        for i,(title,axes,data,bounds) in enumerate([
                ("RGB swatches", "Red / blue, true swatch colours", rgb[:,0,::2], [[0,0],[255,255]]),
                ("HSV distribution", "Hue (OpenCV) / saturation", hsv[:,:2], [[0,0],[180,255]]),
                ("CIELAB distribution", "a* / b*", lab[:,1:], None)]):
            points = [(x,y,tuple(map(int, r["rgb"][::-1])) if i == 0 else COLORS[r["team"]], "")
                      for (x,y),r in zip(data,samples)]
            _scatter(page, (87+527*i,122), title, axes, points, bounds)

    features = [r for r in rows if r.get("feature") is not None]
    points = []
    if len(features) >= 2:
        X = np.array([r["feature"] for r in features], float)
        centered = X-X.mean(axis=0)
        loadings = np.linalg.svd(centered, full_matrices=False)[2][:2]
        if len(loadings) == 2:
            points = [(x,y,COLORS[r["team"]],"") for (x,y),r in zip(centered @ loadings.T,features)]
    _scatter(page, (87,488), "Feature clusters", "PC1 / PC2", points)
    top = max(r["timestamp_s"] for r in rows)
    low = min(r["timestamp_s"] for r in rows)
    scores = [(r["timestamp_s"],r["confidence"],COLORS[r["team"]],"")
              for r in rows if r["confidence"] is not None]
    _scatter(page, (614,488), "Assignment confidence", "Clip time (s) / score", scores, [[low,0],[top,1]])
    snapshots = {}
    for row in rows:
        if row.get("prototypes") is not None:
            snapshots[row["timestamp_s"]] = np.asarray(row["prototypes"], float)
    evolution = []
    if snapshots:
        initial = next(iter(snapshots.values()))
        for time, centers in snapshots.items():
            for team, shift in zip(("A","B"), np.linalg.norm(centers-initial, axis=1)):
                evolution.append((time, shift, COLORS[team], ""))
    _scatter(page, (1141,488), "Prototype drift", "Clip time (s) / L2 from start", evolution)

    _text(page, 35, 838, "Reference vs prediction   /   matched observations", INK, .66)
    for j, predicted in enumerate(COLORS):
        _text(page, 193+j*151, 884, predicted, COLORS[predicted], .49)
    for i, truth in enumerate(("A","B","NONPLAYER")):
        _text(page, 35, 939+61*i, truth, INK)
        for j, predicted in enumerate(COLORS):
            n = sum(r.get("truth")==truth and r["team"]==predicted for r in rows)
            x,y = 178+j*151, 900+61*i
            cv2.rectangle(page, (x,y), (x+143,y+53), GRID if n else (54,39,29), -1)
            _text(page, x+50, y+35, n, INK if not n or truth==predicted else RED, .68)
    groups = defaultdict(list)
    for r in rows:
        if r["team"] in ("A","B"):
            groups[r["temp_track_id"]].append(r)
    changes = []
    for group in groups.values():
        for a,b in zip(group, group[1:]):
            if a["team"] != b["team"]:
                changes.append(b["timestamp_s"])
    _scatter(page, (1141,853), "Within-ID label changes", "Clip time (s) / change index",
             [(t,i,RED,"") for i,t in enumerate(sorted(changes),1)],
             [[low,0],[top,len(changes)]])
    _text(page, 35, 1154, f"{len(rows)} observations   /   {len(groups)} IDs with a team   /   {len(changes)} within-ID label changes", MUTED)
    return page


def render(out, rows, images, comparison):
    """Render the supplied samples only, never interpolating across frame gaps."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    frames, clips = defaultdict(list), defaultdict(list)
    for row in sorted(rows, key=lambda r: (r["clip_id"], r["timestamp_s"])):
        key = (row["clip_id"], row["frame_id"])
        frames[key].append(row)
        clips[row["clip_id"]].append(row)
    if not frames:
        raise ValueError("No sampled observations")
    with av.open(str(out/"annotated_teams.mp4"),"w") as video:
        stream = video.add_stream("libx264", rate=1)
        stream.codec_context.width, stream.codec_context.height = 1920,1080
        stream.codec_context.pix_fmt = "yuv420p"
        stream.codec_context.options = {"preset":"veryfast","crf":"18"}
        for key, group in frames.items():
            canvas = _frame(images[key], *key, group)
            video.mux(stream.encode(av.VideoFrame.from_ndarray(canvas, format="bgr24")))
        video.mux(stream.encode())
    for i,(clip, group) in enumerate(clips.items(),1):
        _save(out/f"team_diagnostics_{i}.png", _clip_plots(clip,group))
    rows = [r for r in comparison if r.get("accuracy") is not None]
    chart = np.full((max(530, 470+len(rows)*28), 1190, 3), BG, np.uint8)
    _text(chart, 38, 52, "TEAM CLASSIFICATION    /    TRADE-OFFS", INK, .86)
    for i,(x,title,label) in enumerate([("coverage","Coverage and accuracy","Coverage / accuracy"),
                                        ("ms_per_row","Latency and accuracy","ms per row / accuracy")]):
        pts = [(r[x],r["accuracy"],COLORS["A"],str(j)) for j,r in enumerate(rows,1) if r.get(x) is not None]
        _scatter(chart, (98+i*590,135), title, label, pts,
                 [[0,0],[1 if x=="coverage" else max([p[0] for p in pts],default=1),1]])
    _text(chart, 38, 448, "ID      METHOD", MUTED)
    _text(chart, 735, 448, "ACCURACY      COVERAGE     MS / ROW", MUTED)
    for j,r in enumerate(rows,1):
        y = 448+28*j
        for x,value in [(38,j),(100,str(r["method"])[:57]),(735,_percent(r["accuracy"])),
                        (898,_percent(r.get("coverage"))),(1055,round(r["ms_per_row"],4) if r.get("ms_per_row") is not None else "-")]:
            _text(chart, x, y, value, INK, .5)
    _save(out/"team_tradeoffs.png", chart)
