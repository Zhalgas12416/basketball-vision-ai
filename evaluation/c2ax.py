"""Compare pinned basketball-specific YOLOX-M with COCO on same exposed tiles."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from evaluation import c2av as avc, c2aw as tiles
from evaluation.c2ar import check
from evaluation.c2au import assess, rates

ROOT=Path("runs/c2ax")
SOURCE=Path("../c2av/runs/c2av")
BASE=Path("../c2aw/runs/c2aw/predictions.json")
PIN="1ad479dd7beaeee0066d95abffe4ba8418e9cfe35de898a8802a689e82f439f2"
MODEL=Path("../basketball-vision-ai/weights/yolox_m_basketball_640.onnx")
SHA="5f2f05c6890f513a06e6c94154363b351c1eefde0c57b2c9b16c2d48557d5c77"
# Author's published 10-class order, documented in scripts/build_basketball_datasets.py.
PLAYER_CLASSES=(3,4,5,6,7)
IDS=tuple(avc.IDS[(i*99+12)//24] for i in range(25))
FREEZE=dict(source_cache=PIN,model_sha=SHA,ids=IDS,regions=tiles.REGIONS,person=.5,ball=.35,
            player_classes=PLAYER_CLASSES,ball_class=0,referee_class=8,nms=.5,
            scope="25 preselected frames from exposed C2AV/C2AW development clip",
            player_target=dict(recall=.8,precision=.8),
            ball_target=dict(hits=5,precision=.8),max_forwards=100)

def decode(raw):
    check(raw.shape==(1,8400,15) and np.isfinite(raw).all(),"Export shape")
    rows=raw[0];cls=rows[:,5:].argmax(axis=1)
    conf=rows[:,4]*rows[np.arange(len(rows)),5+cls]
    out=[]
    for label,accepted,threshold in (("player",PLAYER_CLASSES,.5),("basketball",(0,),.35)):
        ids=np.flatnonzero(np.isin(cls,accepted)&(conf>=threshold)&(conf>0))
        boxes=[];scores=[]
        for i in ids:
            cx,cy,w,h=map(float,rows[i,:4])
            if not (0<=cx<640 and 0<=cy<640 and 0<w<=640 and 0<h<=640):continue
            l,t,r,b=np.clip([cx-w/2,cy-h/2,cx+w/2,cy+h/2],0,640)*2
            if r-l<1 or b-t<1:continue
            boxes.append([float(l),float(t),float(r-l),float(b-t)]);scores.append(float(conf[i]))
        if not boxes:continue
        selected=cv2.dnn.NMSBoxes(boxes,scores,0.,.5)
        for i in selected:
            l,t,w,h=boxes[i]
            out.append([label,[l,t,l+w,t+h],scores[i]])
            if label=="basketball":break
    return out

def score(rows,refs):
    totals=Counter();ball=Counter();err=[]
    for n,outputs in rows:
        p={j:(str(role),box) for j,(role,box) in refs[n].items() if role[0]!="BALL"}
        b=tiles.combine(outputs,"player");c,_=assess(p,b,range(len(b)));totals.update(c)
        z=tiles.combine(outputs,"basketball")
        if not z:ball["no_detection"]+=1;continue
        a=z[0][0];g=refs[n][10][1]
        e=math.hypot((a[0]+a[2]-g[0]-g[2])/2,(a[1]+a[3]-g[1]-g[3])/2)
        err.append(e);ball["within_16" if e<=16 else "wrong"]+=1
    return dict(players=rates(totals),ball=dict(ball),ball_precision=ball["within_16"]/max(1,len(err)),
                ball_median_error_px=float(np.median(err)) if err else None)

def main():
    import av
    start=perf_counter()
    check(avc.digest(BASE)==PIN and avc.digest(MODEL)==SHA,"Model/cache pin")
    for name,pin in avc.PINS.items():check(avc.digest(SOURCE/name)==pin,"Source pin")
    check(len(set(IDS))==25 and IDS[0]==1 and IDS[-1]==900,"Sample")
    baseline=[r for r in json.loads(BASE.read_text())["rows"] if r[0] in IDS]
    check(tuple(r[0] for r in baseline)==IDS,"Paired sample")
    old=json.loads((SOURCE/"predictions.json").read_text())["rows"]
    check(avc.digest(SOURCE/"predictions.json")==tiles.CACHE,"Frame cache")
    hashes={r[0]:(r[1],r[2]) for r in old if r[0] in IDS}
    refs=avc.truth((SOURCE/"roles.csv.download").read_text(),(SOURCE/"gt_gt.txt.download").read_text())
    ROOT.mkdir(parents=True,exist_ok=True)
    check(not any((ROOT/n).exists() for n in ("prereg.json","predictions.json","report.json")),"No rerun")
    avc.write(ROOT/"prereg.json",FREEZE)
    net=cv2.dnn.readNetFromONNX(str(MODEL));net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    data=[];inference=0.;forwards=0
    with av.open(str(SOURCE/"img1.mp4")) as v:
        for n,fr in enumerate(v.decode(v.streams.video[0]),1):
            if n not in hashes:continue
            rgb=fr.to_ndarray(format="rgb24")
            check(hashes[n]==(fr.pts,hashlib.sha256(rgb.tobytes()).hexdigest()),"Frame pin")
            results=[];t=perf_counter()
            for l,u,r,b in tiles.REGIONS:
                # Square crop requires no padding; author-published BGR uint8 -> float32.
                bgr=cv2.resize(rgb[u:b,l:r],(640,640))[:,:,::-1].copy()
                net.setInput(cv2.dnn.blobFromImage(bgr))
                results.append(decode(net.forward()));forwards+=1
            inference+=perf_counter()-t;data.append([n,results])
    check(n==900 and tuple(i for i,r in data)==IDS and forwards==100,"Coverage")
    avc.write(ROOT/"predictions.json",dict(source_cache=PIN,rows=data,inference_s=inference,forwards=forwards))
    cache=json.loads((ROOT/"predictions.json").read_text());check(cache["source_cache"]==PIN,"Cache binding")
    before=score(baseline,refs);after=score(cache["rows"],refs)
    m=after["players"]
    out=dict(scope=FREEZE["scope"],baseline=before,candidate=after,
             player_pass=m["recall"]>=.8 and m["precision"]>=.8,
             ball_pass=after["ball"].get("within_16",0)>=5 and after["ball_precision"]>=.8,
             forwards=forwards,inference_s=inference,total_s=perf_counter()-start,
             cache_sha=avc.digest(ROOT/"predictions.json"),prereg_sha=avc.digest(ROOT/"prereg.json"))
    avc.write(ROOT/"report.json",out);print(json.dumps(out,sort_keys=True))
if __name__=="__main__":main()

