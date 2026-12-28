"""Freeze a paired, source-separated training comparison. No fitting or inference."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from evaluation.hard_negative_queue import overlay, file_sha, queue_digest
from evaluation.hard_negative_studio import ReviewStore


def require(ok,why):
    if not ok:raise ValueError(why)


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def build_plan(manifest,queue,review,negative_overlay):
    require(overlay(queue,review)==negative_overlay,"Overlay differs from explicit human decisions")
    plan=manifest["split_plan"]; groups=plan["development"]; test=set(plan["test"])
    require(len(groups)==3 and len(set(groups))==3 and not set(groups)&test,"Invalid development split")
    require(len(plan["folds"])==3,"Expected three frozen folds")
    old=manifest["items"]
    by_row={}
    hashes=set()
    for i,r in enumerate(old):
        require(r["source"] in groups and r["state"] in ("visible","partial","absent"),"Invalid old source/state")
        require(r["row"] not in by_row and r["array_sha256"] not in hashes,"Repeated original image")
        by_row[r["row"]]=(r["source"],"old")
        hashes.add(r["array_sha256"])
    new=[]
    for i,r in enumerate(queue):
        if review["decisions"][str(i)]!="verified_absent":continue
        require(r["source"] in groups and r["row"] not in by_row
                and r["array_sha256"] not in hashes
                and manifest["excluded"].get(str(r["row"]))=="unverified_absence",
                "New negative out of frozen development eligibility or repeated")
        require(r["kind"] in ("background","hard"),"Unknown nomination type")
        by_row[r["row"]]=(r["source"],"new");hashes.add(r["array_sha256"])
        new.append(dict(queue_index=i,row=r["row"],group=groups.index(r["source"]),
                        array_sha256=r["array_sha256"],patch=f"patch-{i:03d}.png",
                        kind=r["kind"]))
    require(len(new)==len(negative_overlay["negatives"]) and new,"Invalid new negatives")
    near=Counter()
    for a,b,kind in manifest["duplicate_pairs"]:
        if a not in by_row or b not in by_row:continue
        sa,ka=by_row[a];sb,kb=by_row[b]
        if "new" not in (ka,kb):continue
        require(sa==sb,"Near or exact duplicate crosses held source fold")
        require(kind=="near","Exact duplicate within new cohort")
        near["new_new" if ka==kb else "new_old"]+=1
    folds=[]
    for g,f in enumerate(plan["folds"]):
        require(f["validation"]==[groups[g]] and set(f["train"])==set(groups)-{groups[g]}
                and len(f["train"])==2,"Frozen fold changed")
        ot=[i for i,r in enumerate(old) if r["source"]!=groups[g]]
        ov=[i for i,r in enumerate(old) if r["source"]==groups[g]]
        nt=[i for i,r in enumerate(new) if r["group"]!=g]
        nv=[i for i,r in enumerate(new) if r["group"]==g]
        require(ot and ov,"Empty original fold")
        # The old and new index spaces are intentionally separate.
        folds.append(dict(group=g,old_train=ot,control_train=ot,old_validation=ov,
                          new_train=nt,new_validation=nv,
                          counts=dict(old_train=len(ot),old_validation=len(ov),
                                      old_validation_positive=sum(old[i]["state"]!="absent" for i in ov),
                                      old_validation_negative=sum(old[i]["state"]=="absent" for i in ov),
                                      new_train=len(nt),new_validation=len(nv))))
    return dict(schema="negative-fold-plan-v1",status="PLAN_ONLY",queue_sha256=queue_digest(queue),
                old_count=len(old),old_positives=sum(x["state"]!="absent" for x in old),
                new_patches=new,folds=folds,near_pairs=dict(near),
                decision_counts=dict(Counter(review["decisions"].values())),
                gate=dict(primary_threshold=.35,sensitivity_threshold=.05,
                          max_recall_drop_pp=2,max_per_game_drop_pp=5,
                          primary="Reduce false alarms on common held-game cohort without precision loss",
                          stop="Do not fit if original detector makes fewer than 3 false alarms on the added negatives at the primary operating threshold"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("manifest","queue-dir","overlay","features","out"):p.add_argument("--"+n,type=Path,required=True)
    for n in ("manifest-sha256","queue-sha256","receipt-sha256","review-sha256","overlay-sha256"):
        p.add_argument("--"+n,required=True)
    a=p.parse_args()
    require(file_sha(a.manifest)==a.manifest_sha256,"Manifest pin mismatch")
    require(file_sha(a.overlay)==a.overlay_sha256,"Overlay pin mismatch")
    s=ReviewStore(a.queue_dir,a.queue_sha256,a.receipt_sha256)
    require(s.final and file_sha(s.final_path)==a.review_sha256,"Final review pin mismatch")
    result=build_plan(read(a.manifest),s.queue,read(s.final_path),read(a.overlay))
    receipt=read(a.queue_dir/"receipt.json")["patch_sha256"]
    for r in result["new_patches"]:r["patch_sha256"]=receipt[r["patch"]]
    result["inputs"]=dict(manifest_sha256=a.manifest_sha256,receipt_sha256=a.receipt_sha256,
                          review_sha256=a.review_sha256,overlay_sha256=a.overlay_sha256,
                          old_features_sha256=file_sha(a.features))
    with a.out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(dict(status=result["status"],folds=[f["counts"] for f in result["folds"]],
                          near_pairs=result["near_pairs"],decisions=result["decision_counts"],
                          new=len(result["new_patches"]),pins=result["inputs"])))


if __name__=="__main__":
    main()
