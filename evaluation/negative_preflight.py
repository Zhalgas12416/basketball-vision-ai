"""CPU-only exact-patch baseline preflight. Never fits a model."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from adapters import basketball_yolox as model
from evaluation.hard_negative_queue import file_sha
from evaluation.hard_negative_studio import ReviewStore

THRESHOLDS=(.05,.35,.42)


def decisions(raw):
    return {str(t):model.decode(raw,(0,0,640,640),(640,640),t) is not None
            for t in THRESHOLDS}


def summarize(rows,preds):
    if len(rows)!=len(preds) or not rows:raise ValueError("Wrong preflight cohort")
    totals=Counter();groups={};kinds={}
    for row,p in zip(rows,preds,strict=True):
        g=groups.setdefault(str(row["group"]),Counter())
        k=kinds.setdefault(row["kind"],Counter())
        for t in THRESHOLDS:
            key=str(t);value=int(p[key]);totals[key]+=value;g[key]+=value;k[key]+=value
    return dict(total=dict(totals),by_group={i:dict(v) for i,v in groups.items()},
                by_kind={i:dict(v) for i,v in kinds.items()},n=len(rows),
                fit_justified=totals["0.35"]>=3)


def run(plan_path,plan_pin,queue_dir,model_path,out):
    if file_sha(plan_path)!=plan_pin:raise ValueError("Plan pin mismatch")
    p=json.loads(plan_path.read_text())
    if p["status"]!="PLAN_ONLY":raise ValueError("Expected frozen plan")
    pins=p["inputs"]
    s=ReviewStore(queue_dir,p["queue_sha256"],pins["receipt_sha256"])
    if not s.final or file_sha(s.final_path)!=pins["review_sha256"]:
        raise ValueError("Final review pin mismatch")
    rows=p["new_patches"]
    accepted=[i for i in range(len(s.queue)) if s.decisions[str(i)]=="verified_absent"]
    if [r["queue_index"] for r in rows]!=accepted:
        raise ValueError("Plan does not match verified negatives")
    if file_sha(model_path)!=model.SHA256:raise ValueError("Model pin mismatch")
    out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(4)
    start=perf_counter()
    net=cv2.dnn.readNetFromONNX(str(model_path))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    setup=perf_counter()-start
    preds=[];raws=[];times=[]
    for r in rows:
        i=r["queue_index"]; name=s.names[i]
        if name!=r["patch"] or file_sha(queue_dir/name)!=r["patch_sha256"]:
            raise ValueError("Patch differs from plan")
        im=cv2.imread(str(queue_dir/name),cv2.IMREAD_COLOR)
        if im is None or im.shape!=(640,640,3):raise ValueError("Invalid native patch")
        t=perf_counter()
        net.setInput(cv2.dnn.blobFromImage(im))
        raw=net.forward()
        preds.append(decisions(raw));raws.append(raw.copy());times.append(perf_counter()-t)
    with (out/"raw.npz").open("xb") as f:
        np.savez_compressed(f,raw=np.concatenate(raws,axis=0),queue_indices=np.asarray(accepted))
    report=summarize(rows,preds)
    report.update(plan_sha256=plan_pin,model_sha256=model.SHA256,device="CPU",
                  raw_sha256=file_sha(out/"raw.npz"),setup_seconds=setup,
                  forward_decode_seconds=sum(times),median_seconds=float(np.median(times)),
                  wall_seconds=perf_counter()-start,status="PREFLIGHT_ONLY")
    with (out/"report.json").open("x",encoding="utf-8") as f:json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("plan","queue-dir","model","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--plan-sha256",required=True)
    a=p.parse_args();run(a.plan,a.plan_sha256,a.queue_dir,a.model,a.out)


if __name__=="__main__":main()
