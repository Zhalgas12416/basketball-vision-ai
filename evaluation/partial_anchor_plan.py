"""Plan label-guided positive anchors for training ONLY. No GPU or fitting."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from evaluation.hard_negative_queue import file_sha


def plan_anchors(raw,sparse,boxes,states,groups,*,strides=(6400,1600,400),top_k=64,cap=4):
    n=len(states)
    if (raw.shape!=(n,sum(strides),15) or sparse.shape!=(n,len(strides),top_k,15)
            or boxes.shape!=(n,4) or len(groups)!=n or set(groups)!={0,1,2}
            or type(cap) is not int or cap<=0 or top_k<=0 or top_k>min(strides)):
        raise ValueError("Invalid frozen anchor cohort")
    bounds=np.cumsum([0,*strides])
    additions=[];counts=Counter()
    for i,(r,b,state,g) in enumerate(zip(raw,boxes,states,groups,strict=True)):
        selected=[]
        for lo,hi in zip(bounds[:-1],bounds[1:],strict=True):
            ix=np.argsort(-r[lo:hi,4],kind="stable")[:top_k]+lo
            selected.append(ix)
        kept=np.stack(selected)
        if not np.array_equal(r[kept],sparse[i]):
            raise ValueError("Top-objectness cache parity mismatch")
        if state!="partial":continue
        xy,wh=r[:,:2],r[:,2:4]
        valid=((xy>=0)&(xy<640)&(wh>0)&(wh<=640)).all(-1)
        lo=np.clip(xy-wh/2,0,640);hi=np.clip(xy+wh/2,0,640)
        overlap=np.maximum(np.minimum(hi,b[:2]+b[2:])-np.maximum(lo,b[:2]),0).prod(-1)
        iou=overlap/np.maximum((hi-lo).prod(-1)+b[2:].prod()-overlap,1e-6)
        good=valid&(iou>=.5)
        if not good.any():
            counts["not_reachable"]+=1;continue
        if good[kept].any():
            counts["already_retained"]+=1;continue
        chosen=[]
        for lo,hi in zip(bounds[:-1],bounds[1:],strict=True):
            ids=np.flatnonzero(good[lo:hi])+lo
            order=np.lexsort((ids,-iou[ids]))
            chosen.extend(int(j) for j in ids[order[:cap]])
        if not chosen or np.isin(chosen,kept).any():
            raise ValueError("Invalid supplemental training anchors")
        counts["censored"]+=1
        additions.append(dict(row=i,group=int(g),anchors=chosen))
    folds=[]
    for g in range(3):
        train=[a["row"] for a in additions if a["group"]!=g]
        val=[a["row"] for a in additions if a["group"]==g]
        folds.append(dict(held_group=g,added_train_rows=train,withheld_added_rows=val,
                          added_anchor_count=sum(len(a["anchors"]) for a in additions if a["group"]!=g)))
    return dict(schema="partial-anchor-plan-v1",status="PLAN_ONLY",
                rule="Only previously censored partial examples; top IoU >= .5 per stride, ties lower raw index",
                cap_per_stride=cap,top_objectness=top_k,counts=dict(counts),added=additions,folds=folds,
                total_added_anchors=sum(len(a["anchors"]) for a in additions),
                evaluation="Never use label-derived indices at inference. Full 8400-candidate held-source replay for all arms.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("manifest","baseline","features","out"):p.add_argument("--"+n,type=Path,required=True)
    for n in ("manifest-sha256","baseline-sha256","features-sha256","model-sha256"):p.add_argument("--"+n,required=True)
    a=p.parse_args()
    for n in ("manifest","baseline","features"):
        if file_sha(getattr(a,n))!=getattr(a,n+"_sha256"):raise ValueError("Pin mismatch "+n)
    m=json.loads(a.manifest.read_text())
    import torch
    torch.set_num_threads(4)
    full=torch.load(a.baseline,map_location="cpu",weights_only=True)
    sparse=torch.load(a.features,map_location="cpu",weights_only=True)
    if any(d["pin"]!=a.manifest_sha256 or d["model"]!=a.model_sha256 for d in (full,sparse)):
        raise ValueError("Model or manifest mismatch")
    if not torch.equal(full["boxes"],sparse["boxes"]) or not torch.equal(full["groups"],sparse["groups"]):
        raise ValueError("Original cache row mismatch")
    groups=[m["split_plan"]["development"].index(r["source"]) for r in m["items"]]
    states=[r["state"] for r in m["items"]]
    if groups!=full["groups"].tolist() or [s!="absent" for s in states]!=(full["boxes"][:,2]>0).tolist():
        raise ValueError("Manifest alignment mismatch")
    plan=plan_anchors(full["raw"].numpy(),sparse["raw"].numpy(),full["boxes"].numpy(),states,groups)
    if plan["counts"]!={"censored":26,"not_reachable":11,"already_retained":9}:
        raise ValueError("Expected frozen partial cohort")
    plan["pins"]={n:getattr(a,n+"_sha256") for n in ("manifest","baseline","features","model")}
    with a.out.open("x",encoding="utf-8") as f:json.dump(plan,f,indent=2,allow_nan=False)
    print(json.dumps(dict(status=plan["status"],counts=plan["counts"],anchors=plan["total_added_anchors"],
                          folds=[dict(held_group=f["held_group"],images=len(f["added_train_rows"]),
                                      anchors=f["added_anchor_count"]) for f in plan["folds"]])))


if __name__=="__main__":main()
