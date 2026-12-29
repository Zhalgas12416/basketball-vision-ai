"""Frozen TeamTrack 5v5 public test diagnostic; never production or tuning."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

from evaluation.c2ar import check, MODEL_SHA256
from evaluation.c2au import assess, iou, rates
from evaluation.c2at import paired

ROOT = Path("runs/c2av")
PINS = {
    "roles.csv.download": "b4fc676b59033dbd973251458125ea13ef4ef94aa284e8bb92f58bc01911e5a4",
    "gt_gt.txt.download": "36789ab122c99cec32c222bec4098c76ee917c629e53f44cea54971811cf3739",
    "img1.mp4": "f16677a9d0b28fc3fdc6b3bfc052a50947b42f7326856a0b0e963ea3c8399606",
}
CLIP = "Q4_side_480-510"
MODEL = Path("../basketball-vision-ai/weights/object_detection_yolox_2022nov.onnx")
# Manually read the four painted boundary intersections from raw 1920x1080
# frame 1 before detector predictions. Coordinates doubled to native.
CORNERS = ((1016,934),(2838,936),(3408,1304),(456,1296))
IDS = tuple(1+(j*899+49)//99 for j in range(100))
FREEZE = dict(dataset="atomscott/teamtrack v6",clip=CLIP,source=PINS,
              frame_ids=IDS,model_sha=MODEL_SHA256,match_iou=.5,
              threshold_high=.5,threshold_low=.25,nms=.5,
              corners=CORNERS,nominal_court_m=(28,15),margin_m=.5,
              calibration="manual painted boundary; nominal dimensions, not surveyed",
              min_recall=.9,min_precision=.9,max_lost=0,
              ball_diagnostic="same full-frame COCO forward; .35, center error <=16 native pixels; no visible/occluded claim")

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def valid_box(values):
    l,t,r,b=values
    check(all(math.isfinite(v) for v in values) and 0<=l<r<=3840 and 0<=t<b<=2160,"Invalid coordinates")
    return tuple(values)

def truth(roles, mot):
    rows=list(csv.reader(roles.splitlines()))
    check(len(rows)==904 and all(len(r)==45 for r in rows),"CSV schema")
    check(rows[0][0]=="TeamID" and rows[1][0]=="PlayerID" and rows[2][0]=="Attributes" and rows[3][0]=="frame","Header")
    labels=[]
    for c in range(1,45,4):
        team, player=rows[0][c], rows[1][c]
        check(rows[0][c:c+4]==[team]*4 and rows[1][c:c+4]==[player]*4,"Role header")
        check(rows[2][c:c+4]==["bb_height","bb_left","bb_top","bb_width"],"Box layout")
        labels.append((team,player))
    check(len(set(labels))==11 and Counter(t for t,p in labels)=={"0":5,"1":5,"BALL":1} and labels[-1]==("BALL","BALL"),"Explicit 5v5 roles")
    frames={}
    for i,row in enumerate(rows[4:],1):
        check(int(row[0])==i,"CSV frame order")
        boxes={}
        for j,c in enumerate(range(1,45,4)):
            h,l,t,w=map(float,row[c:c+4])
            boxes[j]=(labels[j],valid_box((l,t,l+w,t+h)))
        frames[i]=boxes
    # MOT export truncates fractional CSV xywh to integer pixels; verify each component.
    seen=set()
    for row in csv.reader(mot.splitlines()):
        check(len(row)==10 and row[6:]==["1","-1","-1","-1"],"MOT flags")
        i,j=map(int,row[:2]); l,t,w,h=map(float,row[2:6])
        check(i in frames and j in frames[i] and (i,j) not in seen,"MOT key")
        L,T,R,B=frames[i][j][1]
        check(all(-1e-9<=x-y<1+1e-9 for x,y in zip((L,T,R-L,B-T),(l,t,w,h))),"CSV/MOT mismatch")
        seen.add((i,j))
    check(len(seen)==900*11,"MOT complete")
    return frames

def homography():
    src=np.float32(CORNERS)
    dst=np.float32(((0,0),(28,0),(28,15),(0,15)))
    h=cv2.getPerspectiveTransform(src,dst)
    check(cv2.isContourConvex(src) and np.linalg.matrix_rank(h)==3,"Court shape")
    h*=np.sign((h@[*src[0],1])[2])
    uv=cv2.perspectiveTransform(src[None,:,:],h)[0]
    check(np.max(np.abs(uv-dst))<1e-4,"Corner reprojection")
    return h

def gate(h,box):
    l,_,r,b=box
    u,v,w=h@[(l+r)/2,b,1.]
    if not np.isfinite([u,v,w]).all() or w<=1e-12:
        return None
    x,y=u/w,v/w
    return math.hypot(max(0,-x,x-28),max(0,-y,y-15))<=.5+1e-12

def extend(h,high,low):
    boxes=list(high)
    keep=[i for i,(b,s) in enumerate(high) if gate(h,b) is not False]
    old=list(keep); st=Counter()
    for b,s in sorted(low,key=lambda x:(-x[1],tuple(x[0]))):
        valid_box(b);check(.25<=s<=1,"Candidate score")
        if s>=.5: continue
        st["low_candidates"]+=1
        if gate(h,b) is not True: st["court_rejected"]+=1
        elif any(iou(b,boxes[j][0])>=.5 for j in keep):st["overlap_rejected"]+=1
        else:
            keep.append(len(boxes));boxes.append([b,s]);st["added"]+=1
    return boxes,old,keep,st

def infer_once(net,image,yolox):
    ratio=640/max(image.shape[:2])
    w,h=round(image.shape[1]*ratio),round(image.shape[0]*ratio)
    rgb=np.full((640,640,3),114,np.uint8)
    rgb[:h,:w]=cv2.resize(image,(w,h))
    net.setInput(cv2.dnn.blobFromImage(rgb))
    raw=net.forward()
    # Separate exact NMS decodes of identical raw output, not a second forward.
    def decode(t):
        return [(label,list(map(float,box)),float(score)) for label,box,score
                in yolox.decode(raw,(3840,2160),(w,h),t,.35)]
    high=decode(.5); low=decode(.25)
    return ([[b,s] for l,b,s in high if l=="player"],
            [[b,s] for l,b,s in low if l=="player"],
            [[b,s] for l,b,s in high if l=="basketball"])

def write(path,obj):
    with path.open("x",encoding="utf8") as f:json.dump(obj,f,sort_keys=True,allow_nan=False)

def main():
    import av
    from adapters import yolox
    from configs import config
    start=perf_counter()
    for name,pin in PINS.items():check(digest(ROOT/name)==pin,"Asset pin")
    check(digest(MODEL)==MODEL_SHA256 and config.NMS_IOU==.5,"Model/config")
    refs=truth((ROOT/"roles.csv.download").read_text(),(ROOT/"gt_gt.txt.download").read_text())
    h=homography()
    check(len(set(IDS))==100 and IDS[0]==1 and IDS[-1]==900,"Sample")
    seal=ROOT/"prereg.json"
    check(not any((ROOT/n).exists() for n in ("prereg.json","predictions.json","report.json")),"No rerun")
    write(seal,FREEZE)
    with patch.object(yolox,"MODEL",MODEL):net=yolox._network()
    result=[]; inference=0.
    with av.open(str(ROOT/"img1.mp4")) as video:
        stream=video.streams.video[0]
        check((stream.width,stream.height)==(3840,2160) and str(stream.time_base)=="1/15360","Video shape")
        n=0
        for n,fr in enumerate(video.decode(stream),1):
            check(fr.pts==(n-1)*512,"Frame timestamp mismatch")
            if n not in IDS:continue
            rgb=fr.to_ndarray(format="rgb24")
            check(rgb.shape==(2160,3840,3),"Frame shape")
            t=perf_counter(); high,low,ball=infer_once(net,rgb,yolox);inference+=perf_counter()-t
            result.append([n,fr.pts,hashlib.sha256(rgb.tobytes()).hexdigest(),high,low,ball])
    check(n==900 and tuple(r[0] for r in result)==IDS,"Decode coverage")
    write(ROOT/"predictions.json",dict(prereg_sha=digest(seal),rows=result,inference_s=inference))
    cached=json.loads((ROOT/"predictions.json").read_text())
    check(cached["prereg_sha"]==digest(seal),"Cache binding")
    total={k:Counter() for k in ("full","gated","rescue")}
    pairs=Counter(); gate_pairs=Counter(); st=Counter(); ball=Counter(); errors=[]
    for n,pts,_,high,low,b in cached["rows"]:
        player={j:(str(role),box) for j,(role,box) in refs[n].items() if role[0]!="BALL"}
        boxes,old,kept,stats=extend(h,high,low);st.update(stats)
        full,fl=assess(player,boxes,range(len(high)))
        base,bl=assess(player,boxes,old);after,al=assess(player,boxes,kept)
        for key,c in zip(total,(full,base,after)):total[key].update(c)
        pairs.update(paired(bl,al,kept));gate_pairs.update(paired(fl,bl,old))
        if not b:ball["no_detection"]+=1
        else:
            a=b[0][0]; g=refs[n][10][1]
            err=math.hypot((a[0]+a[2]-g[0]-g[2])/2,(a[1]+a[3]-g[1]-g[3])/2)
            errors.append(err);ball["within_16" if err<=16 else "wrong"]+=1
    m={k:rates(v) for k,v in total.items()}
    passed=m["rescue"]["recall"]>=.9 and m["rescue"]["precision"]>=.9 and max(pairs["lost_refs"],pairs["lost_detection_matches"])==0
    report=dict(scope="one separate public 5v5 outdoor sequence; nominal court calibration",
                metrics=m,rescue_pairs=dict(pairs),court_pairs=dict(gate_pairs),additions=dict(st),
                ball=dict(ball),ball_median_error_px=float(np.median(errors)) if errors else None,
                passed=passed,inference_s=inference,total_s=perf_counter()-start,
                cache_sha=digest(ROOT/"predictions.json"),prereg_sha=digest(seal))
    write(ROOT/"report.json",report);print(json.dumps(report,sort_keys=True))

if __name__=="__main__":main()


