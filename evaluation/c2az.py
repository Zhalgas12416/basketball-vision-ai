"""C2AZ: separate exposed public 4K TeamTrack ball-search diagnostic.

Not C2AO/C2Q, not prospective, not operational absence/visibility scoring.
No training or threshold sweep. No private paths accepted as input.
"""
from collections import Counter
from pathlib import Path
from time import perf_counter
import hashlib
import json
import math

import numpy as np

WIDTH, HEIGHT, SIDE, STRIDE = 3840, 2160, 640, 512
THRESHOLD = np.float32(.35)
RADII = (8, 16, 32)
ARMS = {
    "AJ-treatment": "7ee1131321d08f0fc6616e8a08c6dcff0c9ab0dffedc3124371c74d75cdc8ab8",
    "AL-complete": "17deac915d8e6770164d4effd544014f5839732255633af567ff30d5d36dcc95",
}
SOURCE = Path("../c2av/runs/c2av")
ROOT = Path("runs/c2az")
OLD_PIN = "e51ec8bfe4c079f0f2b97e2d72107eb88d54922752b39302bbb07c6b32ae9579"
BASELINE_PIN = "91bba1921290494e5ae0253172a8d832c844e9f41b96600d7413d21c59dd569d"
CHECKPOINTS = {
    "AJ-treatment": Path("../c2aj/runs/c2aj/trial/treatment.pt"),
    "AL-complete": Path("../c2al/runs/c2al/trial/complete.pt"),
}
UPSTREAM = Path("../c2aj/runs/c2aj/upstream")
BASE = Path("../c2aj/runs/c2aj/yolox_s.pth")
MAX_SECONDS = 300


def require(ok, message):
    if not ok:
        raise ValueError(message)


def anchors(length):
    require(type(length) is int and length >= SIDE, "Invalid native dimension")
    last = length-SIDE
    out = list(range(0, last+1, STRIDE))
    if out[-1] != last:
        out.append(last)
    return tuple(out)


GRID = tuple((x,y) for y in anchors(HEIGHT) for x in anchors(WIDTH))
IDS100 = tuple(1+(j*899+49)//99 for j in range(100))
IDS = tuple(IDS100[(j*99+12)//24] for j in range(25))
FREEZE = dict(scope="exposed public TeamTrack Q4_side_480-510 25 existing samples only",
              width=WIDTH,height=HEIGHT,side=SIDE,stride=STRIDE,grid=GRID,ids=IDS,
              checkpoints=ARMS,threshold=float(THRESHOLD),radii=RADII,
              target_hits=15,target_emitted_hit_precision=.8,
              max_forwards_per_arm=800,max_seconds_per_arm=MAX_SECONDS,
              old_cache_sha=OLD_PIN,specialist_report_sha=BASELINE_PIN,
              input="native BGR uint8 to CHW float32 no resize",
              output="highest valid objectness*class; first tile/row tie; unclipped center",
              absent_labels=False,visibility_labels=False,prospective=False)


def candidates(frame):
    require(frame.shape==(HEIGHT,WIDTH,3) and frame.dtype==np.uint8,"Native BGR uint8")
    for x,y in GRID:
        tile=frame[y:y+SIDE,x:x+SIDE].transpose(2,0,1).astype(np.float32)
        yield (x,y),tile


def select(outputs):
    """All 32 tiles, all 8400 rows. Fail closed on order/count/invalid output."""
    best=None
    for (x,y),(offset,raw) in zip(GRID,outputs,strict=True):
        require(tuple(offset)==(x,y) and isinstance(raw,np.ndarray) and
                raw.shape==(8400,6) and raw.dtype==np.float32 and np.isfinite(raw).all(),
                "Invalid tile order or decoded tensor")
        xy,wh,probs=raw[:,:2],raw[:,2:4],raw[:,4:]
        require(((probs>=0)&(probs<=1)).all(),"Invalid probabilities")
        valid=((xy>=0)&(xy<SIDE)&(wh>0)&(wh<=SIDE)).all(1)
        scores=np.where(valid,probs[:,0]*probs[:,1],np.float32(-1))
        j=int(scores.argmax());score=float(scores[j])
        if score>=float(THRESHOLD) and (best is None or score>best[2]):
            best=[float(xy[j,0])+x,float(xy[j,1])+y,score]
    return best


def positive_score(predictions, labels):
    """One published location per sampled frame; visibility and absence unknown."""
    require(set(predictions)==set(labels)==set(IDS),"Sample mismatch")
    counts=Counter()
    errors=[]
    for n in IDS:
        u,v=labels[n]
        require(math.isfinite(u) and math.isfinite(v) and 0<=u<WIDTH and 0<=v<HEIGHT,
                "Invalid reference center")
        p=predictions[n]
        if p is None:
            counts["missing"]+=1;continue
        require(len(p)==3 and all(math.isfinite(x) for x in p) and 0<=p[0]<WIDTH
                and 0<=p[1]<HEIGHT and float(THRESHOLD)<=p[2]<=1,"Invalid prediction")
        e=math.hypot(p[0]-u,p[1]-v);errors.append(e)
        for r in RADII:counts[f"hit_{r}"]+=int(e<=r)
        counts["wrong_16"]+=int(e>16)
    hits=counts["hit_16"];emitted=len(errors)
    return dict(samples=len(IDS),hits_8=counts["hit_8"],hits_16=hits,
                hits_32=counts["hit_32"],wrong_16=counts["wrong_16"],
                missing=counts["missing"],emitted=emitted,hit_rate=hits/len(IDS),
                emitted_hit_precision=hits/emitted if emitted else None,
                median_emitted_error_px=float(np.median(errors)) if errors else None,
                diagnostic_pass=hits>=15 and emitted>0 and hits/emitted>=.8)


def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def write(path,obj):
    with path.open("x",encoding="utf8") as f:
        json.dump(obj,f,sort_keys=True,allow_nan=False)


def frames(pins):
    import av
    with av.open(str(SOURCE/"img1.mp4")) as video:
        stream=video.streams.video[0]
        require((stream.width,stream.height)==(WIDTH,HEIGHT) and
                str(stream.time_base)=="1/15360","Video shape/clock")
        n=0;seen=[]
        for n,fr in enumerate(video.decode(stream),1):
            require(fr.pts==(n-1)*512,"PTS")
            if n not in pins:continue
            rgb=fr.to_ndarray(format="rgb24")
            require(rgb.shape==(HEIGHT,WIDTH,3) and
                    pins[n]==(fr.pts,hashlib.sha256(rgb.tobytes()).hexdigest()),
                    "Decoded frame pin")
            seen.append(n)
            yield n,fr.pts,pins[n][1],np.ascontiguousarray(rgb[:,:,::-1])
        require(n==900 and tuple(seen)==IDS,"Decode coverage")


def run_arm(arm, deps, pins):
    from evaluation import c2aq
    backend=c2aq._Backend(arm,deps)
    rows=[];calls=0;t=perf_counter()
    try:
        backend.start()
        for n,pts,sha,bgr in frames(pins):
            def output():
                nonlocal calls
                for offset,tile in candidates(bgr):
                    if perf_counter()-t>MAX_SECONDS:raise TimeoutError("Arm budget")
                    raw=backend.decode(tile);calls+=1
                    yield offset,raw
            rows.append([n,pts,sha,select(output())])
        require(calls==800 and tuple(row[0] for row in rows)==IDS,"Forward budget")
        reserved=deps.torch.cuda.max_memory_reserved()/2**20
        return dict(arm=arm,checkpoint=ARMS[arm],calls=calls,
                    seconds=perf_counter()-t,peak_reserved_mib=reserved,rows=rows)
    finally:
        backend.close()


def main():
    from types import SimpleNamespace
    import torch
    from evaluation import c2av as avc, c2ax as ax, c2ao, trainable_ball_trial as trial
    require(tuple(ax.IDS)==IDS and len(GRID)==32 and c2ao.CFG["arms"]==ARMS,
            "Frozen model/sample drift")
    require(torch.cuda.is_available(),"Normal CUDA runtime unavailable")
    for name,pin in avc.PINS.items():require(digest(SOURCE/name)==pin,"Source pin")
    require(digest(SOURCE/"predictions.json")==OLD_PIN,"Prior cache pin")
    require(digest(Path("../c2ax/runs/c2ax/report.json"))==BASELINE_PIN,"Paired comparator pin")
    for name,p in CHECKPOINTS.items():require(digest(p)==ARMS[name],"Checkpoint pin")
    require(digest(BASE)==trial.WEIGHTS_SHA,"Base pin")
    old=json.loads((SOURCE/"predictions.json").read_text())["rows"]
    pins={r[0]:(r[1],r[2]) for r in old if r[0] in IDS}
    require(tuple(pins)==IDS,"Sample order")
    ROOT.mkdir(parents=True,exist_ok=True)
    files=["prereg.json","AJ-treatment.json","AL-complete.json","report.json"]
    require(not any((ROOT/n).exists() for n in files),"No rerun or partial overwrite")
    write(ROOT/"prereg.json",dict(FREEZE,source=avc.PINS,frame_pins=pins,
          torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name()))
    deps=SimpleNamespace(trial=trial,torch=torch,device=torch.device("cuda"),
                         upstream=UPSTREAM,base=BASE,
                         checkpoint_bytes=lambda arm:CHECKPOINTS[arm].read_bytes())
    for arm in ARMS:
        result=run_arm(arm,deps,pins)
        write(ROOT/(arm+".json"),result)
    # Score only after both arms finish and output caches are committed to disk.
    refs=avc.truth((SOURCE/"roles.csv.download").read_text(),(SOURCE/"gt_gt.txt.download").read_text())
    labels={}
    for n in IDS:
        l,t,r,b=refs[n][10][1];labels[n]=((l+r)/2,(t+b)/2)
    metrics={};meta={};predictions={}
    for arm in ARMS:
        path=ROOT/(arm+".json")
        rows=json.loads(path.read_text())
        require(rows["arm"]==arm and rows["checkpoint"]==ARMS[arm] and rows["calls"]==800,
                "Cache arm provenance")
        require(tuple(row[0] for row in rows["rows"])==IDS and
                all(pins[row[0]]==(row[1],row[2]) for row in rows["rows"]),"Cache pairing")
        predictions[arm]={n:p for n,_,_,p in rows["rows"]}
        metrics[arm]=positive_score(predictions[arm],labels)
        meta[arm]=dict(calls=rows["calls"],seconds=rows["seconds"],
                       peak_reserved_mib=rows["peak_reserved_mib"],cache_sha=digest(path))
    def matched(arm,n):
        p=predictions[arm][n];g=labels[n]
        return p is not None and math.hypot(p[0]-g[0],p[1]-g[1])<=16
    paired=Counter()
    for n in IDS:
        a,b=(matched(arm,n) for arm in ARMS)
        paired["both" if a and b else "AJ_only" if a else "AL_only" if b else "neither"]+=1
    out=dict(scope=FREEZE["scope"],metrics=metrics,paired=dict(paired),runtime=meta,
             comparator="C2AX specialist 2 hits / 4 wrong / 19 missing, same 25 frames",
             prereg_sha=digest(ROOT/"prereg.json"))
    write(ROOT/"report.json",out);print(json.dumps(out,sort_keys=True))


if __name__=="__main__":main()
