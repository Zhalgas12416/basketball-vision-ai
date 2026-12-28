"""Plan-only supervision eligibility for incompletely labeled physical-ball crops.

No dataset export, model import, or training. The proposed mask is a synthetic
policy contract, not an implemented or validated YOLOX training loss.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from evaluation.hard_negative_queue import file_sha


def require(ok,msg):
    if not ok: raise ValueError(msg)


def objectness_mask(foreground, policy):
    """True means objectness supervision allowed; foreground comes from assignment."""
    fg=np.asarray(foreground)
    require(fg.dtype==np.bool_ and fg.ndim==1 and len(fg), "Expected one Boolean assignment vector")
    if policy=="foreground_only":
        require(fg.any(),"Positive image has zero assigned foreground")
        return fg.copy()
    if policy=="verified_background":
        require(not fg.any(),"Verified background cannot contain foreground assignments")
        return np.ones_like(fg)
    raise ValueError("Unapproved supervision policy")


def plan(manifest,new_summary,negative_plan):
    sp=manifest["split_plan"];groups=sp["development"]
    require(len(groups)==3 and len(set(groups))==3 and not set(groups)&set(sp["test"]),"Invalid source split")
    require(len(sp["folds"])==3,"Expected three source folds")
    old=[];new=[];neg=[];excluded=[];keys=set();hashes=set();row_ids=set()
    for i,r in enumerate(manifest["items"]):
        s=r["source"];key=(s,int(r["source_pts"]));h=r["array_sha256"]
        require(s in groups and key not in keys and h not in hashes and r["row"] not in row_ids,"Original duplicate or ineligible source")
        keys.add(key);hashes.add(h);row_ids.add(r["row"])
        entry=dict(index=i,group=groups.index(s),state=r["state"])
        if r["state"]=="absent":
            excluded.append(dict(entry,policy="excluded_unconfirmed_background"))
        elif r["state"] in ("visible","partial"):
            old.append(dict(entry,policy="foreground_only"))
        else:
            raise ValueError("Invalid original state")
    require(new_summary["counts"].get("accepted")==len(new_summary["accepted"]),"Inconsistent accepted count")
    for i,r in enumerate(new_summary["accepted"]):
        s=r["source"];key=(s,int(r["source_pts"]));h=r["array_sha256"]
        require(r["split"]=="dev" and s in groups and r["state"] in ("visible","partial") and key not in keys and h not in hashes,
                "New positive duplicate or ineligible source")
        keys.add(key);hashes.add(h)
        new.append(dict(index=i,group=groups.index(s),state=r["state"],policy="foreground_only"))
    negative_keys=set()
    for i,r in enumerate(negative_plan["new_patches"]):
        g=r["group"];h=r["array_sha256"];row=r["row"]
        require(type(g)==int and 0<=g<len(groups) and h not in hashes and row not in row_ids
                and manifest["excluded"].get(str(row))=="unverified_absence" and r["queue_index"] not in negative_keys and r["patch_sha256"],
                "Invalid or duplicate verified negative")
        hashes.add(h);row_ids.add(row);negative_keys.add(r["queue_index"])
        neg.append(dict(index=i,group=g,state="absent",policy="verified_background"))
    require(old and new and neg,"Empty supervision group")
    folds=[]
    for g,f in enumerate(sp["folds"]):
        require(f["validation"]==[groups[g]] and set(f["train"])==set(groups)-{groups[g]},"Changed held source")
        def ids(rows,held):
            return [r["index"] for r in rows if (r["group"]==g)==held]
        baseline={"old_positive":ids(old,False),"verified_background":ids(neg,False)}
        treatment=dict(baseline,new_positive=ids(new,False))
        evaluation={"old_positive":ids(old,True),"new_positive":ids(new,True),
                    "verified_background":ids(neg,True),"old_absence":ids(excluded,True)}
        folds.append(dict(held_group=g,control_train=baseline,treatment_train=treatment,evaluation=evaluation))
    return dict(schema="supervision-eligibility-v1",status="PLAN_ONLY",fit_authorized=False,
                counts=dict(old_positive=len(old),new_positive=len(new),verified_background=len(neg),excluded_old_absence=len(excluded)),
                old_positive=old,new_positive=new,verified_background=neg,excluded_old_absence=excluded,folds=folds)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("manifest","box-summary","negative-plan","out"):p.add_argument("--"+n,type=Path,required=True)
    for n in ("manifest-sha256","box-summary-sha256","negative-plan-sha256"):p.add_argument("--"+n,required=True)
    a=p.parse_args()
    parents={"manifest":(a.manifest,a.manifest_sha256),"box_summary":(a.box_summary,a.box_summary_sha256),"negative_plan":(a.negative_plan,a.negative_plan_sha256)}
    docs={}
    for name,(path,pin) in parents.items():
        require(file_sha(path)==pin,"Input pin changed: "+name)
        docs[name]=json.loads(path.read_bytes())
    report=plan(docs["manifest"],docs["box_summary"],docs["negative_plan"])
    report["inputs"]={k:v[1] for k,v in parents.items()}
    with a.out.open("x",encoding="utf8") as f:json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(dict(counts=report["counts"],folds=[{k:({x:len(y) for x,y in v.items()} if isinstance(v,dict) else v) for k,v in f.items()} for f in report["folds"]],sha256=file_sha(a.out))))


if __name__=="__main__":
    main()
