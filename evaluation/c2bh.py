"""C2BH: frozen prior role classifier transfer, cached specialist proposals only."""
from collections import Counter
from itertools import chain
import hashlib,json
from pathlib import Path
from time import perf_counter

import av
import cv2
import numpy as np
from PIL import Image
from adapters.active_player import cues
from adapters.base_tracker import Observation
from adapters.player_cues import MotionSupport
from evaluation import c2av as o, c2aw as aw, c2ax as ax, c2ay as y
from evaluation.c2au import assess,rates
from evaluation.c2bd import require,sha,write,load
from identification.role_classifier import role_features,score_role

OUT=Path("runs/c2bh-fixed-adapter")
MODEL=Path("../basketball-vision-ai/runs/role_bench_01/model.json")
OUTDOOR=Path("../c2ax/runs/c2ax/predictions.json")
INDOOR=Path("../c2ay/runs/c2ay/specialist.json")
ORIGINAL=Path("../c2av/runs/c2av")
INDIR=Path("../c2ay/runs/c2ay")
PINS={MODEL:"3ec1f1a002a18be39acb0225256963f2ec8ed9e898b27bc749db8aab9fb57629",
      OUTDOOR:"c677d22f789d2fbbc86a80b4c1427d191c47d4d7a3200769d1e97a8c469a5bfc",
      INDOOR:"459c372d8d100b8d9f4dbf8c8e078c7d5f6fcc05e753d0f8db9b5d83e1509e6f",
      ORIGINAL/"predictions.json":"e51ec8bfe4c079f0f2b97e2d72107eb88d54922752b39302bbb07c6b32ae9579"}
FREEZE=dict(scope="Exposed two TeamTrack cameras, existing specialist candidates; no refit or detector rerun",
            model="Previously fitted role_bench_01 combined model; native frame-local cues, court/motion unavailable; exact saved threshold",
            success="Each camera retains >=98% baseline TP and improves precision >=10pp. Diagnostic only; indoor proposal ceiling <90% recall after cross-tile NMS.",
            selected={"outdoor":ax.IDS,"indoor":y.IDS},files={str(k):v for k,v in PINS.items()})


def retained(scores,threshold):
    s=np.asarray(scores,float)
    require(s.ndim==1 and np.isfinite(s).all() and ((s>=0)&(s<=1)).all() and 0<=threshold<=1,"Valid role probability")
    return np.flatnonzero(s>=threshold).tolist()


def filter_frame(rgb, boxes, model, n, fps):
    if not boxes:return []
    people=[Observation("external",n,(n-1)/fps,"player",tuple(box),"yolox",float(s),temp_track_id=f"P{i}") for i,(box,s) in enumerate(boxes)]
    image=Image.fromarray(rgb)
    signals=cues(image,image.size,people,(n-1)/fps,MotionSupport())
    require(all(v["motion"] is None and v["court"] is None for v in signals),"No unsupported context")
    matrix=np.array([role_features(rgb,p.bbox_xyxy,v) for p,v in zip(people,signals,strict=True)])
    return score_role(model,matrix).tolist()


def replay(video, records, model, name, dims, total):
    output=[]
    with av.open(str(video)) as stream:
        require((stream.streams.video[0].width,stream.streams.video[0].height)==dims,"Native shape")
        for n,frame in enumerate(stream.decode(stream.streams.video[0]),1):
            if n not in records:continue
            pts,pixel,boxes=records[n]
            rgb=frame.to_ndarray(format="rgb24")
            require(frame.pts==pts and hashlib.sha256(rgb.tobytes()).hexdigest()==pixel,"Exact source pixels")
            scores=filter_frame(rgb,boxes,model,n,30)
            output.append(dict(n=n,boxes=boxes,scores=scores,indices=retained(scores,model["threshold"])))
    require(n==total and [r["n"] for r in output]==list(records),"Complete frozen coverage")
    write(OUT/(name+".json"),output)


def measure(rows,refs):
    before=Counter();after=Counter()
    for row in rows:
        gt={k:(str(role),box) for k,(role,box) in refs[row["n"]].items() if role[0]!="BALL"}
        boxes=row["boxes"]; a,_=assess(gt,boxes,range(len(boxes)));b,_=assess(gt,boxes,row["indices"])
        before.update(a);after.update(b)
    a,b=rates(before),rates(after)
    return dict(baseline=a,filtered=b,tp_retention=b["tp"]/a["tp"],precision_gain=b["precision"]-a["precision"],
                gate=b["tp"]>=.98*a["tp"] and b["precision"]-a["precision"]>=.10)


def main():
    start=perf_counter();cv2.setNumThreads(2)
    for path,pin in PINS.items():require(sha(path)==pin,"Frozen cache/model")
    for name,pin in chain(((ORIGINAL/k,v) for k,v in o.PINS.items()),((INDIR/k,v) for k,v in y.PINS.items())):
        require(sha(name)==pin,"Public source pin")
    model=load(MODEL)
    require(model["variant"]=="combined" and abs(model["threshold"]-.25)<1e-12,"Frozen policy")
    OUT.mkdir(parents=True,exist_ok=True);require(not any(OUT.iterdir()),"No overwrite")
    write(OUT/"prereg.json",FREEZE)
    hashes={r[0]:(r[1],r[2]) for r in load(ORIGINAL/"predictions.json")["rows"] if r[0] in ax.IDS}
    out={n:(*hashes[n],aw.combine(rows,"player")) for n,rows in load(OUTDOOR)["rows"]}
    indoor={n:(pts,pixel,y.merge(rows,"player")) for n,pts,pixel,rows in load(INDOOR)["rows"]}
    require(tuple(out)==ax.IDS and tuple(indoor)==y.IDS,"Exact cache sample")
    replay(ORIGINAL/"img1.mp4",out,model,"outdoor",(3840,2160),900)
    replay(INDIR/"img1.mp4",indoor,model,"indoor",(y.WIDTH,y.HEIGHT),901)
    refs_out=o.truth((ORIGINAL/"roles.csv.download").read_text(),(ORIGINAL/"gt_gt.txt.download").read_text())
    refs_in=y.parse_roles((INDIR/"roles.csv").read_text())
    result={name:measure(load(OUT/(name+".json")),refs) for name,refs in (("outdoor",refs_out),("indoor",refs_in))}
    result["gate_pass"]=all(result[k]["gate"] for k in ("outdoor","indoor"))
    result["seconds"]=perf_counter()-start
    write(OUT/"report.json",result);print(json.dumps(result,sort_keys=True))


if __name__=="__main__":
    main()
