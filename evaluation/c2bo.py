"""C2BO: disjoint temporal-frame transfer of frozen static occupancy."""
from collections import Counter
import hashlib,json
from pathlib import Path
from time import perf_counter
import av
import cv2
import numpy as np
from evaluation import c2ay as ay,c2ax as ax,c2bj as bj,c2bl as bl,c2bn as bn
from evaluation.c2au import assess,rates
from evaluation.c2bd import require,sha,write,load

OUT=Path("runs/c2bo")
CONTEXT=Path("../c2bl/runs/c2bl/predictions.json")
MIDPOINTS=tuple((a+b)//2 for a,b in zip(ay.IDS,ay.IDS[1:]))
CONTEXT_SHA="ed26e63d9c7b7137e0fa468da3fc3abd3f75d597bf6ffa0ef4590a17efe225fe"
FREEZE=dict(scope="24 disjoint between-sample midpoint frames from same exposed fixed camera and same 30s game; temporal-frame transfer, not independent camera or untouched source",
            ids=MIDPOINTS,context_ids=ay.IDS,context_sha=CONTEXT_SHA,
            weights=ax.SHA,pins=bj.PINS,regions=ay.REGIONS,
            rule="C2BL court and C2BN static rule unchanged. Only original fixed 25 context rows, no target detections adapt the occupancy context.",
            success="Same C2BN gate: >=30% FP reduction vs court and >=.60 precision, <=2 original matched pairs lost",
            max_forwards=144,capture_limit_seconds=180,device="CPU")


def prepare(rgb):
    require(rgb.shape==(1080,1280,3),"Tile shape")
    bgr=np.full((640,640,3),114,np.uint8)
    bgr[:540]=cv2.resize(rgb,(640,540))[:,:,::-1]
    return bgr


def policy(n,boxes,context):
    gate=[i for i,(b,_) in enumerate(boxes) if bl.court_ok(b)]
    row=dict(n=n,boxes=boxes,gate=gate)
    kept=[i for i in gate if not bn.reject(row,i,context)]
    return dict(n=n,boxes=boxes,court=gate,static=kept)


def capture():
    started=perf_counter();cv2.setNumThreads(2)
    require(len(MIDPOINTS)==24 and not set(MIDPOINTS)&set(ay.IDS),"Disjoint frames")
    for name,pin in bj.PINS.items():require(sha(bj.SOURCE/name)==pin,"Source pin")
    require(sha(ax.MODEL)==ax.SHA and sha(CONTEXT)==CONTEXT_SHA,"Pinned model/context")
    context=load(CONTEXT)
    require(tuple(r["n"] for r in context)==ay.IDS,"Context frames")
    OUT.mkdir(parents=True,exist_ok=False);write(OUT/"prereg.json",FREEZE)
    net=cv2.dnn.readNetFromONNX(str(ax.MODEL));net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV);net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    results=[];calls=0
    with av.open(str(bj.SOURCE/"img1.mp4")) as video:
        for n,f in enumerate(video.decode(video.streams.video[0]),1):
            require(f.pts==(n-1)*512,"Native timestamp")
            if n not in MIDPOINTS:continue
            rgb=f.to_ndarray(format="rgb24")
            require(rgb.shape==(1080,6242,3),"Native image")
            pix=hashlib.sha256(rgb.tobytes()).hexdigest();tiles=[]
            for l,t,r,b in ay.REGIONS:
                require(calls<144 and perf_counter()-started<180,"Forward/time cap")
                net.setInput(cv2.dnn.blobFromImage(prepare(rgb[t:b,l:r])))
                tiles.append(ay.specialist(net.forward()));calls+=1
            row=policy(n,ay.merge(tiles,"player"),context)
            results.append(dict(row,pts=f.pts,pixel_sha=pix))
    require(n==901 and tuple(r["n"] for r in results)==MIDPOINTS and calls==144,"Complete capture")
    write(OUT/"predictions.json",dict(rows=results,calls=calls,seconds=perf_counter()-started))
    write(OUT/"seal.json",dict(pred_sha=sha(OUT/"predictions.json"),prereg_sha=sha(OUT/"prereg.json")))


def score():
    seal=load(OUT/"seal.json")
    require(seal["pred_sha"]==sha(OUT/"predictions.json") and seal["prereg_sha"]==sha(OUT/"prereg.json"),"Sealed predictions")
    cache=load(OUT/"predictions.json")
    refs=ay.parse_roles((bj.SOURCE/"roles.csv").read_text());totals={k:Counter() for k in ("baseline","court","static")};lost=0
    for row in cache["rows"]:
        gt={k:(str(role),box) for k,(role,box) in refs[row["n"]].items() if role[0]!="BALL"};m={}
        for name,ids in (("baseline",range(len(row["boxes"]))),("court",row["court"]),("static",row["static"])):
            c,m[name]=assess(gt,row["boxes"],ids);totals[name].update(c)
        lost+=sum(j!=m["static"].get(i) for i,j in m["court"].items())
    r={k:rates(v) for k,v in totals.items()}
    r["fp_reduction"]=(totals["court"]["fp"]-totals["static"]["fp"])/totals["court"]["fp"]
    r["lost_original_matches"]=lost
    r["gate_pass"]=r["fp_reduction"]>=.3 and r["static"]["precision"]>=.6 and lost<=2
    r.update(calls=cache["calls"],seconds=cache["seconds"],seal=seal)
    write(OUT/"report.json",r);print(json.dumps(r,sort_keys=True))


if __name__=="__main__":
    capture();score()
