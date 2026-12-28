"""Replay prior matched frozen/deep checkpoints on the 46 old partial crops.

No new optimizer, feature adaptation, training, or production change.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from evaluation.hard_negative_queue import file_sha
from evaluation.partial_head_trial import image_at,load_coco,load_probe,score,require

GAMES=(4,1,3)
PINS={
    "deep4.pt":"b29e8fb092cee6d68c1ed5d55a41d27ca5da6e01aae0cf2274693640e032cc9d",
    "deep1.pt":"b31aefb156d708b720db1f97f1319452280e83b30364c9520b94909560fb9c4a",
    "deep3.pt":"41c9b2d157e7e4ea9caf3cc2f30fdcc0eb233e2715b6c138a652b5e52259da99",
    "frozen4.pt":"9091999b5e629b5cf077b789eb6405ef2485edeb9c672982c979d1978cfe9da0",
    "frozen1.pt":"64895f56fa3cde64cf2aa310aa135503a0da31df3f42a4ac810098ae7dbebafa",
    "frozen3.pt":"00d11f099ff02ad3c1c86be671b529a8805593398304672eda1e3dbe623333f4",
}


def install_checkpoint(net,values,expected_numel):
    import torch
    target=dict(zip(net.keys,net.params,strict=True))
    require(isinstance(values,dict) and set(values)<=set(target),"Unexpected checkpoint keys")
    require(sum(v.numel() for v in values.values())==expected_numel,"Wrong trained parameter count")
    for k,v in values.items():
        require(v.shape==target[k].shape and v.dtype==target[k].dtype and torch.isfinite(v).all(),"Invalid checkpoint tensor")
    with torch.no_grad():
        for k,v in values.items():target[k].copy_(v.to(target[k].device))


def summarize(rows):
    totals={};groups={}
    for r in rows:
        mode,t,st=r["mode"],r["threshold"],r["status"]
        for table,key in ((totals,mode),(groups,str(r["group"]))):
            if table is groups:
                d=table.setdefault(key,{}).setdefault(mode,{})
            else:d=table.setdefault(key,{})
            d.setdefault(t,dict(tp=0,fp=0,none=0))[st]+=1
    return dict(totals=totals,per_group=groups)


def run(a):
    import cv2,torch
    require(file_sha(a.manifest)==a.manifest_sha256 and file_sha(a.features)==a.features_sha256,
            "Input pin mismatch")
    m=json.loads(a.manifest.read_text());coco=load_coco(a.dataset,m)
    cache=torch.load(a.features,map_location="cpu",weights_only=True)
    require(cache["pin"]==a.manifest_sha256 and cache["model"]==a.model_sha256,"Cache mismatch")
    groups=[m["split_plan"]["development"].index(r["source"]) for r in m["items"]]
    states=[r["state"] for r in m["items"]]
    require(groups==cache["groups"].tolist() and (cache["boxes"][:,2]>0).tolist()==[s!="absent" for s in states],"Row mismatch")
    ids={g:[i for i,(st,k) in enumerate(zip(states,groups,strict=True)) if st=="partial" and k==g] for g in range(3)}
    require([len(ids[g]) for g in range(3)]==[29,14,3],"Unexpected partial cohort")
    for name,pin in PINS.items():require(file_sha(a.checkpoints/name)==pin,"Checkpoint pin mismatch: "+name)
    require(not a.out.exists(),"Output exists")
    rows=[];times=[];peak=0;start=perf_counter()
    for g,game in enumerate(GAMES):
        for mode in ("frozen","deep"):
            t=perf_counter();net,model=load_probe(a.model,a.model_sha256)
            values=torch.load(a.checkpoints/f"{mode}{game}.pt",map_location="cpu",weights_only=True)
            if mode=="frozen":
                require(all(k.startswith("head.obj_preds.") for k in values),"Frozen checkpoint includes body")
            install_checkpoint(net,values,579 if mode=="frozen" else 23264403)
            del values
            with torch.inference_mode():
                for i in ids[g]:
                    im=image_at(a.dataset,m,coco,i)
                    raw=net(torch.from_numpy(cv2.dnn.blobFromImage(im)).cuda()).cpu().numpy()
                    for th in (.35,.05):
                        rows.append(dict(row=i,group=g,mode=mode,threshold=str(th),
                                         status=score(raw,model,cache["boxes"][i].tolist(),th)))
                    if perf_counter()-start>120:raise TimeoutError("Prior-depth diagnostic deadline")
            peak=max(peak,torch.cuda.max_memory_reserved()/2**20)
            times.append(dict(group=g,mode=mode,seconds=perf_counter()-t))
            del net
            torch.cuda.empty_cache()
    require(len(rows)==46*2*2,"Incomplete partial replay")
    stats=summarize(rows)
    result=dict(scope="Exposed partial-only native crop diagnostic; previous weights, no fitting",
                checkpoints=PINS,**stats,rows=rows,times=times,
                elapsed_seconds=perf_counter()-start,peak_reserved_mib=peak)
    with a.out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k not in ("rows","checkpoints")}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("manifest","features","dataset","model","checkpoints","out"):p.add_argument("--"+n,type=Path,required=True)
    for n in ("manifest-sha256","features-sha256","model-sha256"):p.add_argument("--"+n,required=True)
    run(p.parse_args())


if __name__=="__main__":main()
