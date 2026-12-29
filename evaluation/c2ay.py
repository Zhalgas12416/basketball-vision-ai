"""Independent panoramic indoor camera, frozen COCO vs basketball-specific role contrast."""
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
from PIL import Image
from evaluation import c2av as avc, c2ax as spec
from evaluation.c2ar import check, MODEL_SHA256
from evaluation.c2au import assess, rates
ROOT=Path("runs/c2ay")
WIDTH,HEIGHT=6242,1080
PINS={"roles.csv":"25f60074cc817e3fd8ba0d61de0a6ee2bc9d9238197309241a55dc01b0e7912d",
      "img1.mp4":"cac337bf8526cba201651ac55f72b61226b5732c649f568461c77d446202eba4"}
IDS=tuple(1+(i*900+12)//24 for i in range(25))
XPOS=tuple((i*(WIDTH-1280)+2)//5 for i in range(6))
REGIONS=tuple((x,0,x+1280,HEIGHT) for x in XPOS)
FREEZE=dict(clip="P3_fisheye_90-120",dataset="TeamTrack v6 basketball_side_2/test",
            source=PINS,ids=IDS,regions=REGIONS,models=[MODEL_SHA256,spec.SHA],
            person=.5,ball=.35,nms=.5,internal_seam_margin=6,
            court_gate=False,scope="independent indoor venue; role CSV only; no tuning",
            max_forwards=300,target_recall=.9,target_precision=.9)

def parse_roles(text):
    rows=list(csv.reader(text.splitlines()))
    check(len(rows)==905 and all(len(row)==45 for row in rows),"CSV shape")
    check([r[0] for r in rows[:4]]==["TeamID","PlayerID","Attributes","frame"],"CSV header")
    labels=[]
    for c in range(1,45,4):
        team,player=rows[0][c],rows[1][c]
        check(rows[0][c:c+4]==[team]*4 and rows[1][c:c+4]==[player]*4,"Role order")
        check(rows[2][c:c+4]==["bb_height","bb_left","bb_top","bb_width"],"Box order")
        labels.append((team,player))
    check(len(set(labels))==11 and Counter(t for t,p in labels)=={"0":5,"1":5,"BALL":1} and labels[-1]==("BALL","BALL"),"Role semantics")
    result={}
    for n,row in enumerate(rows[4:],1):
        check(int(row[0])==n,"Frame alignment")
        boxes={}
        for j,c in enumerate(range(1,45,4)):
            h,l,t,w=map(float,row[c:c+4])
            check(all(math.isfinite(v) for v in (h,l,t,w)) and 0<=l<l+w<=WIDTH and 0<=t<t+h<=HEIGHT,"Box")
            boxes[j]=(labels[j],(l,t,l+w,t+h))
        result[n]=boxes
    return result

def specialist(raw):
    check(raw.shape==(1,8400,15) and np.isfinite(raw).all(),"Export shape")
    # Same raw decoded class mapping as C2AX, reject bottom-pad centres explicitly.
    r=raw.copy()
    invalid=(r[0,:,1]>=540)|(r[0,:,3]>540)
    r[0,invalid,4]=0.
    hits=[]
    for lab,(l,t,x,y),s in spec.decode(r):
        if t>=HEIGHT:continue
        hits.append([lab,[l,t,x,min(y,HEIGHT)],s])
    return hits

def merge(tiles,label):
    cand=[]
    for (x,_,right,_),rows in zip(REGIONS,tiles,strict=True):
        for lab,(l,t,r,b),score in rows:
            if lab!=label:continue
            check(0<=l<r<=1280 and 0<=t<b<=HEIGHT,"Crop box")
            if (x>0 and l<=6) or (right<WIDTH and r>=1274):continue
            cand.append([[l+x,t,r+x,b],score])
    if not cand:return []
    if label=="basketball":return [max(cand,key=lambda x:x[1])]
    box=[[l,t,r-l,b-t] for (l,t,r,b),s in cand]
    return [cand[i] for i in cv2.dnn.NMSBoxes(box,[s for _,s in cand],0.,.5)]

def score(data,refs):
    total=Counter();ball=Counter();errs=[]
    for n,pts,sha,rows in data:
        gt={j:(str(role),box) for j,(role,box) in refs[n].items() if role[0]!="BALL"}
        b=merge(rows,"player");c,_=assess(gt,b,range(len(b)));total.update(c)
        p=merge(rows,"basketball")
        if not p:ball["no_detection"]+=1;continue
        a=p[0][0];g=refs[n][10][1];e=math.hypot((a[0]+a[2]-g[0]-g[2])/2,(a[1]+a[3]-g[1]-g[3])/2)
        errs.append(e);ball["within_16" if e<=16 else "wrong"]+=1
    return dict(players=rates(total),ball=dict(ball),ball_median_error_px=float(np.median(errs)) if errs else None)

def collect(kind,net,old_hashes=None):
    import av
    from adapters import yolox
    data=[];seconds=0.;calls=0
    with av.open(str(ROOT/"img1.mp4")) as v:
        stream=v.streams.video[0];n=0
        check((stream.width,stream.height)==(WIDTH,HEIGHT) and str(stream.time_base)=="1/15360","Video shape")
        for n,f in enumerate(v.decode(stream),1):
            check(f.pts==(n-1)*512,"PTS")
            if n not in IDS:continue
            rgb=f.to_ndarray(format="rgb24")
            check(rgb.shape==(HEIGHT,WIDTH,3),"Native shape")
            pin=hashlib.sha256(rgb.tobytes()).hexdigest()
            if old_hashes is not None:check(old_hashes[n]==(f.pts,pin),"Paired pixels")
            rows=[];t=perf_counter()
            for l,u,r,b in REGIONS:
                view=rgb[u:b,l:r]
                if kind=="COCO":
                    hits=[[lab,list(map(float,box)),float(s)] for lab,box,s in yolox._infer(net,Image.fromarray(view),.5,.35)]
                else:
                    bgr=np.full((640,640,3),114,np.uint8)
                    bgr[:540]=cv2.resize(view,(640,540))[:,:,::-1]
                    net.setInput(cv2.dnn.blobFromImage(bgr));hits=specialist(net.forward())
                rows.append(hits);calls+=1
            seconds+=perf_counter()-t;data.append([n,f.pts,pin,rows])
    check(n==901 and tuple(x[0] for x in data)==IDS and calls==150,"Coverage")
    return data,seconds,calls

def main():
    from adapters import yolox
    from configs import config
    start=perf_counter()
    for f,h in PINS.items():check(avc.digest(ROOT/f)==h,"Source hash")
    check(avc.digest(avc.MODEL)==MODEL_SHA256 and avc.digest(spec.MODEL)==spec.SHA and config.NMS_IOU==.5,"Model pins")
    refs=parse_roles((ROOT/"roles.csv").read_text())
    check(not any((ROOT/f).exists() for f in ("prereg.json","coco.json","specialist.json","report.json")),"No rerun")
    avc.write(ROOT/"prereg.json",FREEZE)
    with patch.object(yolox,"MODEL",avc.MODEL):net=yolox._network()
    b,bs,bc=collect("COCO",net);del net
    avc.write(ROOT/"coco.json",dict(rows=b,seconds=bs,calls=bc))
    old_hashes={n:(pts,sha) for n,pts,sha,_ in b}
    net=cv2.dnn.readNetFromONNX(str(spec.MODEL));net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    a,aas,ac=collect("specialist",net,old_hashes);del net
    avc.write(ROOT/"specialist.json",dict(rows=a,seconds=aas,calls=ac))
    # Reload persisted outputs before scoring.
    base=score(json.loads((ROOT/"coco.json").read_text())["rows"],refs)
    alt=score(json.loads((ROOT/"specialist.json").read_text())["rows"],refs)
    p=alt["players"]
    out=dict(scope=FREEZE["scope"],baseline=base,candidate=alt,
             passed=p["recall"]>=.9 and p["precision"]>=.9,seconds=[bs,aas],
             forwards=bc+ac,total_s=perf_counter()-start,cache_sha=[avc.digest(ROOT/f) for f in ("coco.json","specialist.json")],
             prereg_sha=avc.digest(ROOT/"prereg.json"))
    avc.write(ROOT/"report.json",out);print(json.dumps(out,sort_keys=True))
if __name__=="__main__":main()

