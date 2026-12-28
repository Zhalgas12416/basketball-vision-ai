"""Read-only stratification of pinned, previously exposed native ball crop outputs."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np

from evaluation.hard_negative_queue import file_sha


def first_failure(raw,box,threshold):
    if raw.ndim!=2 or raw.shape[1]!=15 or not np.isfinite(raw).all():
        raise ValueError("Invalid detector outputs")
    if box.shape!=(4,) or not np.isfinite(box).all():
        raise ValueError("Invalid box")
    xy,wh=raw[:,:2],raw[:,2:4]
    valid=((xy>=0)&(xy<640)&(wh>0)&(wh<=640)).all(1)
    lo=np.clip(xy-wh/2,0,640);hi=np.clip(xy+wh/2,0,640)
    over=np.maximum(np.minimum(hi,box[:2]+box[2:])-np.maximum(lo,box[:2]),0).prod(1)
    union=(hi-lo).prod(1)+box[2:].prod()-over
    good=valid&(over/np.maximum(union,1e-6)>=.5)
    obj=raw[:,4];ball=raw[:,5];cls=raw[:,5:].argmax(1)==0;score=obj*ball
    vals=np.where(valid&cls,score,-1)
    j=int(vals.argmax());pred=bool(vals[j]>=threshold)
    if not (box[2:]>0).all():return ("absent_alarm" if pred else "absent_clear",pred,None)
    best_obj=float(obj[good].max()) if good.any() else None
    if not good.any():reason="geometry"
    elif not (good&(obj>=threshold)).any():reason="objectness"
    elif not (good&(score>=threshold)).any():reason="ball_factor"
    elif not (good&(score>=threshold)&cls).any():reason="class_gate"
    elif not pred or not good[j]:reason="ranking"
    else:reason="hit"
    return reason,pred,best_obj


def size_group(box):
    s=max(box[2:])
    return "<8" if s<8 else "8-11" if s<12 else "12-15" if s<16 else "16-23" if s<24 else "24+"


def audit(raw,boxes,states,groups):
    if not (len(raw)==len(boxes)==len(states)==len(groups)) or not len(raw):
        raise ValueError("Misaligned cohort")
    result={}
    for t in (.35,.05):
        counts=defaultdict(Counter);objects=defaultdict(list);tp=fp=fn=0
        for row,box,state,g in zip(raw,boxes,states,groups,strict=True):
            if state not in ("absent","partial","visible") or ((state=="absent") != (box[2]<=0)):
                raise ValueError("State/box mismatch")
            reason,pred,best_obj=first_failure(row,box,t)
            hit=reason=="hit";tp+=hit;fp+=pred and not hit
            fn+=state!="absent" and not hit
            if state=="absent":continue
            for key in ("all",state,f"{state}:{size_group(box)}",f"{state}:group{g}"):
                counts[key][reason]+=1
            if best_obj is not None:objects[state].append(best_obj)
        result[str(t)]=dict(totals=dict(tp=tp,fp=fp,fn=fn),
                            losses={k:dict(v) for k,v in counts.items()},
                            max_correct_objectness={k:dict(n=len(v),p25=float(np.quantile(v,.25)),
                                median=float(np.median(v)),p75=float(np.quantile(v,.75)),maximum=max(v)) for k,v in objects.items()})
    return result


def training_eligibility(raw,boxes,states,groups):
    if not (len(raw)==len(boxes)==len(states)==len(groups)) or raw.ndim!=4 or raw.shape[-1]!=15:
        raise ValueError("Misaligned top-candidate cache")
    results=defaultdict(Counter)
    for row,box,state,g in zip(raw,boxes,states,groups,strict=True):
        xy,wh=row[...,:2],row[...,2:4]
        valid=((xy>=0)&(xy<640)&(wh>0)&(wh<=640)).all(-1)
        lo=np.clip(xy-wh/2,0,640);hi=np.clip(xy+wh/2,0,640)
        over=np.maximum(np.minimum(hi,box[:2]+box[2:])-np.maximum(lo,box[:2]),0).prod(-1)
        iou=over/np.maximum((hi-lo).prod(-1)+box[2:].prod()-over,1e-6)
        positive=valid&(iou>=.5)
        negative=valid&(iou<.2)&(row[...,5]>=.25)&(row[...,4]>=.01)
        for key in (f"all:{state}",f"group{g}:{state}"):
            c=results[key];c["examples"]+=1;c["with_positive"]+=int(positive.any())
            c["positive_anchors"]+=int(positive.sum());c["negative_anchors"]+=int(negative.sum())
    return {k:dict(v) for k,v in results.items()}


def prior_replay(manifest,replay):
    if replay["differences"]:raise ValueError("Prior replay mismatch")
    g=manifest["split_plan"]["development"]
    result=defaultdict(Counter)
    for item,o in zip(manifest["items"],replay["outcomes"],strict=True):
        if o["game"]!=(4,1,3)[g.index(item["source"])] or o["positive"]!=(item["state"]!="absent"):
            raise ValueError("Prior replay row mismatch")
        for mode in ("baseline","class","objectness"):
            for t in (.35,.05):
                key=f"{mode}_{t}"
                result[item["state"]+":"+key][o[key][0]]+=1
    return {k:dict(v) for k,v in result.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("manifest","baseline","replay","features","out"):p.add_argument("--"+n,type=Path,required=True)
    for n in ("manifest-sha256","baseline-sha256","replay-sha256","features-sha256","model-sha256"):p.add_argument("--"+n,required=True)
    a=p.parse_args()
    for n in ("manifest","baseline","replay","features"):
        if file_sha(getattr(a,n))!=getattr(a,n+"_sha256"):raise ValueError("Input pin mismatch: "+n)
    m=json.loads(a.manifest.read_text())
    import torch
    torch.set_num_threads(4)
    d=torch.load(a.baseline,map_location="cpu",weights_only=True)
    if d["pin"]!=a.manifest_sha256 or d["model"]!=a.model_sha256:
        raise ValueError("Frozen model or manifest mismatch")
    states=[r["state"] for r in m["items"]]
    groups=[m["split_plan"]["development"].index(r["source"]) for r in m["items"]]
    if (d["groups"].tolist()!=groups or (d["boxes"][:,2]>0).tolist()!=[s!="absent" for s in states]
            or d["raw"].shape!=(len(states),8400,15)):
        raise ValueError("Cache row alignment mismatch")
    result=audit(d["raw"].numpy(),d["boxes"].numpy(),states,groups)
    if result["0.35"]["totals"]!=dict(tp=174,fp=45,fn=452) or result["0.05"]["totals"]!=dict(tp=240,fp=110,fn=386):
        raise ValueError("Original baseline totals changed")
    feature=torch.load(a.features,map_location="cpu",weights_only=True)
    if (feature["pin"]!=a.manifest_sha256 or feature["model"]!=a.model_sha256
            or feature["groups"].tolist()!=groups or not torch.equal(feature["boxes"],d["boxes"])
            or feature["raw"].shape!=(len(states),3,64,15)):
        raise ValueError("Top-candidate cache alignment mismatch")
    eligibility=training_eligibility(feature["raw"].numpy(),feature["boxes"].numpy(),states,groups)
    report=dict(training_eligibility=eligibility,scope="Exposed development crops, not independent or frame-level accuracy",
                input_pins={n:getattr(a,n+"_sha256") for n in ("manifest","baseline","replay","features","model")},
                stages=result,prior_frozen_head=prior_replay(m,json.loads(a.replay.read_text())))
    with a.out.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps({"partial":{str(t):result[str(t)]["losses"]["partial"] for t in (.35,.05)},
                      "objectness":result["0.35"]["max_correct_objectness"],"training_eligibility":eligibility,
                      "prior_partial":{k:v for k,v in report["prior_frozen_head"].items() if k.startswith("partial:")}}))


if __name__=="__main__":main()
