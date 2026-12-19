"""Compare the same native video frame before and after track recovery."""
from collections import defaultdict
from contextlib import ExitStack
from fractions import Fraction

import av
import cv2
import numpy as np


CLOCK = Fraction(1, 90000)
BG, WHITE, MUTED = (38, 26, 16), (247, 245, 238), (201, 185, 162)
ORIGINAL, DIRECT, RECOVERED, TRUTH = (240, 175, 100), (182, 225, 57), (58, 193, 255), (184, 120, 255)


def box(row):
    return tuple(float(row[k]) for k in ("x1", "y1", "x2", "y2"))


def overlap(a, b):
    w = max(0, min(a[2], b[2])-max(a[0], b[0]))
    h = max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = sum((r-x)*(d-y) for x,y,r,d in (a,b))-w*h
    return w*h/union if union else 0.


def nearest(group, ref, original=False):
    if ref is None:
        return []
    scores = []
    for p in group:
        bounds = p["original_box"] if original else box(p)
        if bounds is not None:
            scores.append((overlap(bounds, box(ref)), p))
    return sorted(scores, key=lambda z: -z[0])


def text(image, x, y, s, color=WHITE, size=.61, thickness=1):
    cv2.putText(image, s, (x,y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA)


def number(x):
    return f"{x:.2f}" if x is not None else "-"


def compare(image, frame_id, t, group, refs, target, region):
    slow = region is not None
    h, w = image.shape[:2]
    if region:
        l, u, r, d = region
        cx, cy = (l+r)/2, (u+d)/2
        scale = min(1., max(1.6*(d-u)/h, 2*(r-l)/w))
        w, h = max(1,round(scale*w)), max(1,round(scale*h))
        left = max(0, min(image.shape[1]-w, round(cx-w/2)))
        top = max(0, min(image.shape[0]-h, round(cy-h/2)))
    else:
        left = top = 0
    factor = min(944/w,590/h)
    pw, ph = round(w*factor), round(h*factor)
    view = cv2.resize(image[top:top+h,left:left+w],(pw,ph))
    screen = np.full((860,1920,3), BG, np.uint8)
    text(screen,24,38,"01   ORIGINAL TRACKS",ORIGINAL,.76,2)
    text(screen,982,38,"02   OFFLINE RECOVERY",DIRECT,.76,2)
    text(screen,1390,38,f"Frame {frame_id}    /    {t:.3f} s    /    "+("0.25x" if slow else "1x"))

    def xy(x,y):
        return round((x-left)*pw/w),round((y-top)*ph/h)

    for offset, original in ((12,True),(964,False)):
        x, y = offset+(944-pw)//2,60+(590-ph)//2
        panel = screen[y:y+ph,x:x+pw]
        panel[:] = view
        for p in group:
            bounds = p["original_box"] if original else box(p)
            if bounds is None:
                continue
            a,b,r,d = bounds
            l,u = xy(a,b)
            z,k = xy(r,d)
            if l>=pw or u>=ph or z<0 or k<0:
                continue
            color = ORIGINAL if original else RECOVERED if p["original_box"] is None else DIRECT
            cv2.rectangle(panel,(l,u),(z,k),color,2)
            name = p["original_id"] if original else p["player_id"]
            title = f'{name} / {p["team"] or "?"}'
            if slow and name!=p["temp_track_id"]:
                title += f'   {p["temp_track_id"]}'
            width = cv2.getTextSize(title,0,.5,1)[0][0]
            x0, y0 = max(0,min(l,pw-width-10)),max(24,u)
            cv2.rectangle(panel,(x0,y0-23),(x0+width+10,y0),BG,-1)
            text(panel,x0+5,y0-6,title,color,.5)
        for p in refs:
            a,b,r,d = box(p)
            l,u = xy(a,b)
            z,k = xy(r,d)
            for x0,y0,dx,dy in ((l,u,1,1),(z,u,-1,1),(l,k,1,-1),(z,k,-1,-1)):
                cv2.line(panel,(x0,y0),(x0+dx*10,y0),TRUTH,2)
                cv2.line(panel,(x0,y0),(x0,y0+dy*10),TRUTH,2)
    text(screen,24,691,"REFERENCE",TRUTH)
    text(screen,480,691,"TRACK AND IDENTITY",ORIGINAL)
    text(screen,975,691,"SOURCE",DIRECT)
    text(screen,1410,691,"ASSOCIATION",RECOVERED)
    if target:
        text(screen,24,730,target["subject"]+"   /   "+target["visibility"])
        before = nearest(group,target,True)
        after = nearest(group,target)
        old = before[0][0] if before else 0.
        new = after[0][0] if after else 0.
        text(screen,24,764,f"IoU   {old:.2f}   to   {new:.2f}",MUTED)
        text(screen,24,798,"Nearby   "+"  ".join(f'{p["temp_track_id"]} {s:.2f}' for s,p in after[:3] if s>0),MUTED,.49)
        if new<.5:
            text(screen,480,730,"No match at IoU >= 0.5",TRUTH)
        else:
            p = after[0][1]
            text(screen,480,730,f'{p["temp_track_id"]}   /   Offline {p["player_id"]}')
            text(screen,480,764,f'Live   {p.get("live_id") or "-"}     Jersey read   {p["number_read"] or "-"}',MUTED)
            text(screen,480,798,"Identity score   "+number(p["identity_confidence"]),MUTED)
            text(screen,975,730,p["provenance"])
            text(screen,975,764,"Box score   "+number(p["confidence"]),MUTED)
            text(screen,1410,730,str(p["reason"])[:39],WHITE,.54)
            text(screen,1410,764,"Cost   "+number(p["association_cost"]),MUTED)
            if "#" in p["player_id"] and p["player_id"]!=target["subject"]:
                text(screen,1410,798,"Check identity",TRUTH)
    else:
        text(screen,24,730,"No focus label",MUTED)
        text(screen,480,730,f"{len(group)} tracks")
        text(screen,975,730,"Direct observations",DIRECT)
        text(screen,1410,730,"Additional tracks",RECOVERED)
    text(screen,24,842,"Pink corners show annotations. Gold boxes mark added observations. Scores are model evidence, not calibrated probabilities.",MUTED,.5)
    return screen


def plots(out, groups, targets, start, end):
    samples = []
    votes = 0
    for i in range(start,end+1):
        target = targets.get(i)
        after = nearest(groups[i],target)
        old = nearest(groups[i],target,True)
        matched = after and after[0][0]>=.5
        p = after[0][1] if matched else {}
        votes += int(bool(p.get("vote",p.get("number_read"))))
        samples.append((old[0][0] if old else 0.,after[0][0] if after else 0.,
                        p.get("confidence"),p.get("identity_confidence"),votes))
    for name,title,series,limit in (
        ("track_continuity","Reference overlap (IoU)",[(0,"Original",ORIGINAL),(1,"Recovered",DIRECT)],1),
        ("tracking_confidence","Evidence scores",[(2,"Box",RECOVERED),(3,"Identity",DIRECT)],1),
        ("jersey_evidence","Cumulative jersey evidence",[(4,"Votes",DIRECT)],max(1,votes))):
        image = np.full((390,1200,3),BG,np.uint8)
        text(image,45,43,title,WHITE,.8,2)
        for j in range(5):
            y = 310-52*j
            cv2.line(image,(85,y),(1150,y),(70,60,52),1)
            text(image,20,y+5,f"{j*limit/4:.2f}",MUTED,.5)
            x = 85+round(j*1065/4)
            text(image,x-15,340,str(round(start+j*(end-start)/4)),MUTED,.5)
        text(image,550,375,"Source frame",MUTED)
        for j,(column,label,color) in enumerate(series):
            text(image,780+170*j,43,label,color)
            prior = None
            for k,row in enumerate(samples):
                v = row[column]
                if v is None:
                    prior = None
                    continue
                point = (85+round(k*1065/max(1,end-start)),310-round(208*v/limit))
                if prior:
                    cv2.line(image,prior,point,color,2,cv2.LINE_AA)
                cv2.circle(image,point,3,color,-1)
                prior = point
        if not cv2.imwrite(str(out/(name+".png")),image):
            raise OSError(name)


def render(video, out, rows, truth, start, end, subject):
    """Write 1x and quarter-speed views from one decode pass, preserving source PTS."""
    groups, refs = defaultdict(list),defaultdict(list)
    for p in rows:
        groups[p["frame_id"]].append(p)
    for p in truth:
        refs[int(p["frame_id"])].append(p)
    if not groups or not min(groups)<=start<=end<=max(groups):
        raise ValueError("Review range outside tracking interval")
    first,last = min(groups),max(groups)
    targets = {i:p for i,g in refs.items() for p in g if p["subject"]==subject}
    boxes = [box(p) for i,p in targets.items() if start<=i<=end]
    if not boxes:
        raise ValueError("No annotations for review subject")
    x,y,r,b = zip(*boxes)
    region = min(x),min(y),max(r),max(b)
    out.mkdir(exist_ok=True,parents=True)
    files = [out/"annotated_player_tracking.mp4",out/"a2_recovery_review.mp4"]
    with ExitStack() as stack:
        src = stack.enter_context(av.open(str(video)))
        stream = src.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        outputs = []
        for path,speed in zip(files,(1,4)):
            dst = stack.enter_context(av.open(str(path),"w"))
            enc = dst.add_stream("libx264",rate=(stream.average_rate or Fraction(30))/speed)
            enc.codec_context.width,enc.codec_context.height = 1920,860
            enc.codec_context.pix_fmt = "yuv420p"
            enc.codec_context.options = {"preset":"veryfast","crf":"19"}
            enc.codec_context.time_base = CLOCK
            outputs.append((dst,enc,speed))
        origin = {}
        for i,frame in enumerate(src.decode(stream)):
            if frame.time is None:
                raise ValueError("Missing presentation time")
            if i==0:
                zero = frame.time
            if i<first:
                continue
            t = frame.time-zero
            if any(abs(t-p["timestamp_s"])>1e-6 for p in groups[i]):
                raise ValueError(f"Timestamp mismatch at frame {i}")
            image = frame.to_ndarray(format="bgr24")
            for dst,enc,speed in outputs:
                if speed==4 and not start<=i<=end:
                    continue
                screen = compare(image,i,t,groups[i],refs[i],targets.get(i),region if speed==4 else None)
                result = av.VideoFrame.from_ndarray(screen,format="bgr24")
                result.time_base = CLOCK
                result.pts = round(speed*(t-origin.setdefault(speed,t))/CLOCK)
                dst.mux(enc.encode(result))
            if i==last:
                break
        else:
            raise ValueError("Incomplete source interval")
        for dst,enc,_ in outputs:
            dst.mux(enc.encode())
    for file,count in zip(files,(last-first+1,end-start+1)):
        with av.open(str(file)) as check:
            if check.streams.video[0].frames!=count:
                raise ValueError("Encoded frame count mismatch")
    plots(out,groups,targets,start,end)
