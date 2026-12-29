"""Four fixed overlapping high-resolution tiles: exposed public C2AV development diagnostic."""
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

from evaluation import c2av as prev
from evaluation.c2ar import check, MODEL_SHA256
from evaluation.c2au import assess, rates

ROOT=Path("runs/c2aw")
SOURCE=Path("../c2av/runs/c2av")
CACHE="e51ec8bfe4c079f0f2b97e2d72107eb88d54922752b39302bbb07c6b32ae9579"
REGIONS=tuple((x,384,x+1280,1664) for x in (0,896,1792,2560))
FREEZE=dict(source_cache=CACHE,regions=REGIONS,model=MODEL_SHA256,person=.5,ball=.35,
            nms=.5,internal_seam_margin=6,primary="tile-only ungated; same raw thresholds",
            secondary="identical tile cache with nominal C2AV court gate",
            max_forwards=400,scope="exposed C2AV frames, no generalization claim",
            diagnostic_target=dict(recall=.8,precision=.8,ball_hits=20),
            deployment_target=dict(recall=.9,precision=.9))

def map_box(box,region):
    l,t,r,b=box
    x,y,X,Y=region
    check(0<=l<r<=X-x and 0<=t<b<=Y-y,"Tile box")
    # Six native pixels at internal edges; don't reject true full-image edges.
    if ((x>0 and l<=6) or (y>0 and t<=6) or
        (X<3840 and r>=X-x-6) or (Y<2160 and b>=Y-y-6)):
        return None
    return [l+x,t+y,r+x,b+y]

def combine(rows,label):
    candidates=[]
    for i, hits in enumerate(rows):
        for lab,box,score in hits:
            if lab!=label:continue
            mapped=map_box(box,REGIONS[i])
            if mapped is not None:candidates.append([mapped,score])
    if not candidates:return []
    if label=="basketball":return [max(candidates,key=lambda b:b[1])]
    coords=[[l,t,r-l,b-t] for (l,t,r,b),s in candidates]
    inds=cv2.dnn.NMSBoxes(coords,[s for b,s in candidates],0.,.5)
    return [candidates[i] for i in inds]

def main():
    import av
    from adapters import yolox
    from configs import config
    start=perf_counter()
    check(prev.digest(SOURCE/"predictions.json")==CACHE,"Baseline cache pin")
    for name,pin in prev.PINS.items():check(prev.digest(SOURCE/name)==pin,"Source pin")
    check(prev.digest(prev.MODEL)==MODEL_SHA256 and config.NMS_IOU==.5,"Detector pin")
    old=json.loads((SOURCE/"predictions.json").read_text())["rows"]
    check(tuple(r[0] for r in old)==prev.IDS,"Sample binding")
    hashes={r[0]:(r[1],r[2]) for r in old}
    refs=prev.truth((SOURCE/"roles.csv.download").read_text(),(SOURCE/"gt_gt.txt.download").read_text())
    ROOT.mkdir(parents=True,exist_ok=True)
    check(not any((ROOT/n).exists() for n in ("prereg.json","predictions.json","report.json")),"No rerun")
    prev.write(ROOT/"prereg.json",FREEZE)
    with patch.object(yolox,"MODEL",prev.MODEL):net=yolox._network()
    data=[];inference=0.;forwards=0
    with av.open(str(SOURCE/"img1.mp4")) as video:
        stream=video.streams.video[0];n=0
        for n,fr in enumerate(video.decode(stream),1):
            if n not in hashes:continue
            rgb=fr.to_ndarray(format="rgb24")
            check(hashes[n]==(fr.pts,hashlib.sha256(rgb.tobytes()).hexdigest()),"Frame pin")
            rows=[];t=perf_counter()
            for l,u,r,b in REGIONS:
                crop=Image.fromarray(rgb[u:b,l:r])
                rows.append([[lab,list(map(float,box)),float(score)] for lab,box,score in
                             yolox._infer(net,crop,.5,.35)])
                forwards+=1
            inference+=perf_counter()-t
            data.append([n,rows])
    check(n==900 and tuple(i for i,r in data)==prev.IDS and forwards==400,"Decode/forward coverage")
    prev.write(ROOT/"predictions.json",dict(source_cache=CACHE,rows=data,forwards=forwards,inference_s=inference))
    cache=json.loads((ROOT/"predictions.json").read_text())
    check(cache["source_cache"]==CACHE,"Cache binding")
    totals={k:Counter() for k in ("tile","tile_gate")};balls=Counter();errs=[];h=prev.homography()
    pairs=Counter()
    for n,rows in cache["rows"]:
        players={j:(str(role),box) for j,(role,box) in refs[n].items() if role[0]!="BALL"}
        pred=combine(rows,"player");ball=combine(rows,"basketball")
        keep=[i for i,(b,s) in enumerate(pred) if prev.gate(h,b) is not False]
        a,al=assess(players,pred,range(len(pred)));g,gl=assess(players,pred,keep)
        totals["tile"].update(a);totals["tile_gate"].update(g);pairs.update(prev.paired(al,gl,keep))
        if not ball:balls["no_detection"]+=1
        else:
            b=ball[0][0];g=refs[n][10][1]
            err=math.hypot((b[0]+b[2]-g[0]-g[2])/2,(b[1]+b[3]-g[1]-g[3])/2)
            errs.append(err);balls["within_16" if err<=16 else "wrong"]+=1
    metrics={k:rates(c) for k,c in totals.items()}
    m=metrics["tile"]
    out=dict(scope=FREEZE["scope"],metrics=metrics,court_pairs=dict(pairs),ball=dict(balls),
             ball_median_error_px=float(np.median(errs)) if errs else None,
             player_diagnostic_pass=m["recall"]>=.8 and m["precision"]>=.8,
             ball_diagnostic_pass=balls["within_16"]>=20,
             forwards=forwards,inference_s=inference,total_s=perf_counter()-start,
             cache_sha=prev.digest(ROOT/"predictions.json"),prereg_sha=prev.digest(ROOT/"prereg.json"))
    prev.write(ROOT/"report.json",out);print(json.dumps(out,sort_keys=True))
if __name__=="__main__":main()

