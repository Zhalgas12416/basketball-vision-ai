"""C2BK: one D-FINE architecture contrast and fixed raw-YOLOX confirmation."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter

import av
import cv2
import numpy as np
from PIL import Image
from evaluation import c2ay as ay, c2bj as bj
from evaluation.c2au import assess, rates
from evaluation.c2bd import require, sha, write, load

OUT=Path("runs/c2bk")
DATA=Path("../c2bj/runs/c2bj")
MODEL=Path("../c2bh/runs/c2bk-preflight")
MODEL_PINS={"config.json":"a8e3c1ecda6040f54c27834b3f79c0d05181c77a70555262228924cec2aee59e",
            "preprocessor_config.json":"7e9e2245806aa3ef068a5321f5eebee3116fa4cec560173231954ffaca930eca",
            "model.safetensors":"8ff4a8332cf9507209fa443058d00752ebfede3f8cb497b91d4238369e3a57f7"}
RAW_SHA="83086303d1eb2cae0c9d8e5072acaf64fc5a40c70eb1cccb9257b86760352465"
PRIOR_SHA="bc16472c42659172dab2dd59dad283e06e095478c6a798e7801b8f6556dc8f9a"
FREEZE=dict(scope="Exposed C2AY indoor sample; architecture diagnostic, not independent generalization",
            model="ustc-community/dfine-small-obj2coco @ 2b548d12a7623d674bb2aa2bf24022ce090b7736 Apache-2.0",
            model_pins=MODEL_PINS,raw_sha=RAW_SHA,prior_sha=PRIOR_SHA,frames=ay.IDS,regions=ay.REGIONS,
            input="same 1280x1080 views; RGB resize 640x540 pad 114 to 640x640; pinned official processor; CPU FP32",
            classes={"person":0,"sports_ball":32},probability="sigmoid, class winner; person >=.5, sports ball >=.35",
            fusion="DFine standalone with same C2AY seam/NMS; consensus only retains D-FINE person boxes with IoU>=.5 to any raw specialist winner top100/tile. Ball center within16px of specialist class-specific top100/tile, max D-FINE score among confirmed candidates.",
            gate="each arm: player recall >=.90 and precision >=.80 intermediate diagnostic; ball >=15/25 location hits and emitted-hit precision >=.80, unknown visibility; no deployment",
            max_forwards=150,capture_limit_seconds=180)


def tile_proposals(probs, boxes):
    require(probs.shape==(300,80) and boxes.shape==(300,4),"Output shape")
    require(np.isfinite(probs).all() and np.isfinite(boxes).all() and np.all((0<=probs)&(probs<=1)),"Finite outputs")
    cls=probs.argmax(axis=1)
    out=[]
    for i,(cx,cy,w,h) in enumerate(boxes.astype(float)):
        label={0:"player",32:"basketball"}.get(int(cls[i]))
        score=float(probs[i,cls[i]])
        if label is None or score<(.5 if label=="player" else .35):continue
        if not (0<=cx<1 and 0<=cy<540/640 and 0<w<=1 and 0<h<=1):continue
        l,t,r,b=np.clip([(cx-w/2)*1280,(cy-h/2)*1280,(cx+w/2)*1280,(cy+h/2)*1280],0,1280)
        b=min(b,1080.)
        if r-l>=1 and b-t>=1:out.append([label,[float(l),float(t),float(r),float(b)],score])
    return out


def agreement(detections, raw):
    if not len(raw):return []
    output=[]
    area=(raw[:,2]-raw[:,0])*(raw[:,3]-raw[:,1])
    for box,score in detections:
        b=np.array(box)
        inter=np.maximum(np.minimum(raw[:,2:],b[2:])-np.maximum(raw[:,:2],b[:2]),0).prod(axis=1)
        union=area+(b[2]-b[0])*(b[3]-b[1])-inter
        if np.any(inter>=.5*union):output.append((box,score))
    return output


def near_ball(box, raw):
    if not len(raw):return False
    b=np.array(box);center=(b[:2]+b[2:])/2
    return bool(np.any(np.sum(((raw[:,:2]+raw[:,2:])/2-center)**2,axis=1)<=256))


def seam_merge(tiles):
    out=[]
    for (x,_,right,_),rows in zip(ay.REGIONS,tiles,strict=True):
        for lab,(l,t,r,b),score in rows:
            if lab!="basketball":continue
            if (x>0 and l<=6) or (right<ay.WIDTH and r>=1274):continue
            out.append(([l+x,t,r+x,b],score))
    return sorted(out,key=lambda item:-item[1])


def raw_pool(frame,target,mode):
    pool=[]
    for tile,region in zip(frame,ay.REGIONS,strict=True):
        boxes,scores=bj.native(tile,region)
        pool.append(boxes[bj.rank(scores,target,mode)[:100]])
    return np.concatenate(pool,axis=0)


def capture():
    import torch
    from transformers import AutoImageProcessor,DFineForObjectDetection
    torch.set_num_threads(2);cv2.setNumThreads(2)
    require(not torch.cuda.is_available(),"CPU-only process")
    for name,pin in MODEL_PINS.items():require(sha(MODEL/name)==pin,"Model pin")
    for name,pin in bj.PINS.items():require(sha(bj.SOURCE/name)==pin,"Source pin")
    require(sha(DATA/"raw.npz")==RAW_SHA and sha(DATA/"report.json")==PRIOR_SHA,"Prior pin")
    rows=load(bj.SOURCE/"specialist.json")["rows"]; pins=bj.frame_pins(rows)
    OUT.mkdir(parents=True,exist_ok=False);write(OUT/"prereg.json",FREEZE)
    start=perf_counter()
    proc=AutoImageProcessor.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False,use_fast=False)
    model=DFineForObjectDetection.from_pretrained(MODEL,local_files_only=True,use_safetensors=True,trust_remote_code=False).eval()
    require(model.config.id2label[0]=="person" and model.config.id2label[32]=="sports ball","Exact label map")
    out=[];calls=0
    with av.open(str(bj.SOURCE/"img1.mp4")) as video,torch.inference_mode():
        for n,f in enumerate(video.decode(video.streams.video[0]),1):
            if n not in pins:continue
            require(perf_counter()-start<=180,"Capture time cap")
            rgb=f.to_ndarray(format="rgb24")
            require(rgb.shape==(1080,6242,3) and pins[n]==(f.pts,hashlib.sha256(rgb.tobytes()).hexdigest()),"Matched pixels")
            tiles=[]
            for l,t,r,b in ay.REGIONS:
                require(calls<150 and perf_counter()-start<=180,"Forward/time cap")
                padded=np.full((640,640,3),114,np.uint8)
                padded[:540]=cv2.resize(rgb[t:b,l:r],(640,540))
                inputs=proc(images=Image.fromarray(padded),return_tensors="pt")
                require(tuple(inputs["pixel_values"].shape)==(1,3,640,640),"Input shape")
                pred=model(**inputs);calls+=1
                tiles.append(tile_proposals(pred.logits[0].sigmoid().cpu().numpy(),pred.pred_boxes[0].cpu().numpy()))
            out.append([n,f.pts,pins[n][1],tiles])
    require(n==901 and tuple(x[0] for x in out)==ay.IDS and calls==150,"Capture completeness")
    write(OUT/"predictions.json",dict(rows=out,seconds=perf_counter()-start,calls=calls))
    write(OUT/"seal.json",dict(pred_sha=sha(OUT/"predictions.json"),prereg_sha=sha(OUT/"prereg.json")))


def score():
    seal=load(OUT/"seal.json")
    require(seal["pred_sha"]==sha(OUT/"predictions.json") and seal["prereg_sha"]==sha(OUT/"prereg.json"),"Seal")
    require(sha(DATA/"raw.npz")==RAW_SHA and sha(DATA/"report.json")==PRIOR_SHA,"Raw pin")
    cache=load(OUT/"predictions.json")
    with np.load(DATA/"raw.npz",allow_pickle=False) as archive:raw=archive["rows"]
    refs=ay.parse_roles((bj.SOURCE/"roles.csv").read_text())
    totals={k:Counter() for k in ("dfine","agreement")}
    for (n,_,_,tiles),frame in zip(cache["rows"],raw,strict=True):
        gt={k:(str(role),box) for k,(role,box) in refs[n].items() if role[0]!="BALL"}
        players=[(box,s) for box,s in ay.merge(tiles,"player")]
        balls=seam_merge(tiles)
        pool=raw_pool(frame,"player","winner"); bp=raw_pool(frame,"ball","specific")
        for k,p,z in (("dfine",players,balls),("agreement",agreement(players,pool),[v for v in balls if near_ball(v[0],bp)])):
            c,_=assess(gt,p,range(len(p)));totals[k].update(c)
            if z:
                hit=bj.ball(refs[n][10][1],np.array([z[0][0]]))
                totals[k]["ball_hits" if hit else "ball_wrong"]+=1
            else:totals[k]["ball_missing"]+=1
    out={}
    for k,v in totals.items():
        a=rates(v) if v["tp"]+v["fp"] else dict(tp=0,fp=0,fn=v["fn"],precision=None,recall=0.)
        emitted=v["ball_hits"]+v["ball_wrong"]
        a.update(ball_hits=v["ball_hits"],ball_wrong=v["ball_wrong"],ball_missing=v["ball_missing"],ball_precision=v["ball_hits"]/emitted if emitted else None)
        a["player_gate"]=a["recall"]>=.9 and (a["precision"] or 0)>=.8
        a["ball_gate"]=a["ball_hits"]>=15 and (a["ball_precision"] or 0)>=.8
        out[k]=a
    out.update(seconds=cache["seconds"],calls=cache["calls"],seal=seal)
    write(OUT/"report.json",out)
    print(json.dumps(out,sort_keys=True))


def main():
    capture();score()


if __name__=="__main__":
    main()
