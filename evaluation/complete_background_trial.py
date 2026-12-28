"""C.2AL: matched masked vs complete-positive objectness, review-gated."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch

from evaluation.complete_crop_review import load_panel,summarize
from evaluation.hard_negative_queue import file_sha
from evaluation.trainable_ball_trial import (
    Dataset,create_model,seed_all,init_gpu,step,evaluate,smoke,require,HELD
)

PANEL="124a1796a566f68109e786df126671972d14d1608a17ec3881272c786c0b7354"
REVIEW="462ac807b5a8cf8c2676f25da32f98ae2e5cbfd99887999ad25081a951fab09e"
SUMMARY="f2300b9e754b87956bbdf9c03750d8bc9b9114be6f9b28c204e71cde17035acc"
SEED=5729


def matched_schedule(positive,negative,steps):
    if not 1<=steps<=300:raise ValueError("Step budget")
    pools={}
    for g in (1,2):
        for state in ("partial","visible"):
            pool=[(r["kind"],r["index"]) for r in positive if r["group"]==g and r["state"]==state]
            if len(pool)<3: raise ValueError("Insufficient complete-positive source/state")
            pools[g,state]=sorted(pool)
        neg=[("verified_background",r["index"]) for r in negative if r["group"]==g]
        if not neg:raise ValueError("Missing verified backgrounds")
        pools[g,"absent"]=sorted(neg)
    p_rng=random.Random(SEED);n_rng=random.Random(SEED+1)
    return [[p_rng.choice(pools[1+i%2,"partial" if (i//2)%2 else "visible"]),
             n_rng.choice(pools[1+i%2,"absent"])] for i in range(steps)]


def verified(base,steps):
    folder=base/"c2ak/runs/c2ak/review";p=load_panel(folder,PANEL)
    require(file_sha(folder/"reviews.json")==REVIEW and file_sha(folder/"review-summary.json")==SUMMARY,"Human review changed")
    doc=json.loads((folder/"reviews.json").read_bytes())
    summary=summarize(p,doc,PANEL)
    require(summary==json.loads((folder/"review-summary.json").read_bytes()) and summary["counts"]=={"single_confirmed":57},"Review incomplete")
    d=Dataset(base)
    for r in p["cases"]:
        a,t,row=d.get(r["kind"],r["index"],cache=True)
        with Image.open(folder/r["file"]) as im:require(np.array_equal(a,np.asarray(im)[:,:,::-1]),"Reviewed pixels differ")
        require(row["box"]==r["box"] and row["group"]==r["group"] and row["state"]==r["state"],"Reviewed identity differs")
    negative=[r for r in d.plan["verified_background"] if r["group"]!=HELD]
    schedule=matched_schedule(summary["complete_positive"],negative,steps)
    for batch in schedule:
        for k,i in batch:d.get(k,i,cache=True)
    return d,schedule


def trial(base,steps,out):
    require(not out.exists(),"Existing trial")
    smoke_file=base/"c2al/runs/c2al/smoke-cuda.json"
    require(smoke_file.exists(),"Complete-positive CUDA smoke required")
    s=json.loads(smoke_file.read_bytes())
    require(s["full_positive"] and s["reload_equal"] and s["reserved_mib"]<=6144,"Smoke failure")
    require(s["seconds"][0]+(steps-1)*max(1.0,4*s["seconds"][1])<=540,"Time budget")
    d,schedule=verified(base,steps)
    out.mkdir(parents=True,exist_ok=False)
    (out/"schedule.json").write_text(json.dumps(schedule,indent=2),encoding="utf8")
    print(json.dumps(dict(schedule_sha256=file_sha(out/"schedule.json"),steps=steps)),flush=True)
    run=base/"c2aj/runs/c2aj";dev=torch.device("cuda");results={}
    for arm,full in (("masked",False),("complete",True)):
        seed_all();init_gpu()
        model=create_model(run/"upstream",run/"yolox_s.pth",full_positive=full).to(dev)
        opt=torch.optim.SGD(model.parameters(),lr=.0005,momentum=.9,weight_decay=5e-4)
        scaler=torch.amp.GradScaler("cuda",init_scale=16.,growth_interval=100000)
        start=time.monotonic()
        for j,batch in enumerate(schedule):
            require(time.monotonic()-start<600,"Arm time cap")
            last=step(model,opt,scaler,[d.get(k,i,cache=True) for k,i in batch],dev)
            if j==0 or (j+1)%50==0:print(json.dumps(dict(arm=arm,step=j+1,loss=last["total_loss"],seconds=time.monotonic()-start)),flush=True)
        elapsed=time.monotonic()-start
        torch.save(model.state_dict(),out/f"{arm}.pt")
        stats=evaluate(model,d,dev)
        results[arm]=dict(steps=steps,training_seconds=elapsed,loss=last,full_positive=full,
                          peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,**stats)
        (out/f"{arm}-report.json").write_text(json.dumps(results[arm],indent=2),encoding="utf8")
        print(json.dumps(results[arm]),flush=True)
        del model,opt,scaler
        torch.cuda.empty_cache()
    (out/"report.json").write_text(json.dumps(results,indent=2),encoding="utf8")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("check","smoke-cpu","smoke-cuda","trial"))
    p.add_argument("--base",type=Path,required=True);p.add_argument("--out",type=Path);p.add_argument("--steps",type=int,default=300)
    a=p.parse_args()
    if a.mode=="check":
        d,s=verified(a.base,a.steps);print(json.dumps(dict(count=57,steps=len(s),unique_positive=len({x[0] for x in s}),unique_negative=len({x[1] for x in s}))))
    elif a.mode.startswith("smoke"):
        r=smoke(a.base,a.mode.split("-")[1],full_positive=True);r["full_positive"]=True
        with a.out.open("x",encoding="utf8") as f:json.dump(r,f,indent=2)
    else:trial(a.base,a.steps,a.out)

if __name__=="__main__":main()
