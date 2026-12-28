"""Blind additional native annotation sessions around known partial/occlusion transitions.

Only metadata nominates frames; no state or positive label is generated.
Reuse the original local no-audio Studio clips through read-only use of
hardlinks, independent annotations and exact timestamp/pixel provenance.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import re

from evaluation.hard_negative_queue import canonical,file_sha,digest_bytes


def rank(c):
    return sha256(f"5729/{c['session']}/{c['clip']}/{c['frame']}".encode()).hexdigest()


def session_digest(d):
    return sha256(canonical({k:v for k,v in d.items() if k!="labels"})).hexdigest()


def choose_targets(rows,docs,groups,limit=20):
    known=defaultdict(set);pool=defaultdict(dict)
    for s,d in docs.items():
        if d["sha256"] not in groups or d["mode"]!="blind":raise ValueError("Ineligible source session")
        for c in d["clips"]:
            known[d["sha256"]].update(c["source_pts"][j] for j in c["targets"])
    for s,d in docs.items():
        g=groups.index(d["sha256"]);rs=[r for r in rows if r["session"]==s]
        if any(r["source"]!=d["sha256"] for r in rs):raise ValueError("Source row mismatch")
        clips=defaultdict(list)
        for r in rs:clips[r["clip"]].append(r)
        for seq in clips.values():
            seq.sort(key=lambda r:int(r["frame"]))
            for k,r in enumerate(seq):
                if r["uncertain"]!="0":continue
                ann=d["labels"][str(int(r["sample"])-1)];ci=ann["clip"];j=ann["clip_frame"]
                ticks=d["clips"][ci]["source_pts"];tb=Fraction(*d["time_base"])
                if ticks[j]!=int(r["source_pts"]) or j!=int(r["frame"]) or ann["state"]!=r["state"]:
                    raise ValueError("Original timestamp or state mismatch")
                def add(target,reason):
                    if 0<=target<len(ticks) and ticks[target] not in known[d["sha256"]]:
                        key=(s,ci,target)
                        pool[g].setdefault(key,dict(session=s,clip=ci,frame=target,
                                                   source_pts=ticks[target],group=g,reason=reason))
                if r["state"]=="partial":
                    step=ticks[1]-ticks[0]
                    if step<=0 or any(b-a!=step for a,b in zip(ticks,ticks[1:])):
                        raise ValueError("Nonuniform native cadence")
                    for sec in (Fraction(1,10),Fraction(1,4)):
                        off=round(sec/(step*tb))
                        for sign in (-1,1):add(j+sign*off,"partial-neighbor")
                elif r["state"]=="occluded":
                    for k2 in (k-1,k+1):
                        if 0<=k2<len(seq) and seq[k2]["state"] in ("partial","visible") and seq[k2]["uncertain"]=="0":
                            jo=int(seq[k2]["frame"])
                            for frac in (Fraction(1,4),Fraction(1,2),Fraction(3,4)):
                                add(round(j+(jo-j)*frac),"occlusion-transition")
    selected=[];detail=[]
    for g in range(len(groups)):
        picked=[];seen=set();counts=Counter();times=defaultdict(list);avail=list(pool[g].values())
        while len(picked)<limit:
            eligible=[c for c in avail if c["source_pts"] not in seen and counts[c["session"],c["clip"]]<4
                      and all(abs(c["source_pts"]-t)*Fraction(*docs[c["session"]]["time_base"])>=Fraction(1,4)
                              for t in times[c["session"],c["clip"]])]
            if not eligible:break
            c=min(eligible,key=lambda c:(counts[c["session"],c["clip"]],c["reason"]!="partial-neighbor",rank(c)))
            picked.append(c);avail.remove(c);seen.add(c["source_pts"])
            key=c["session"],c["clip"];counts[key]+=1;times[key].append(c["source_pts"])
        selected.extend(picked);detail.append(dict(group=g,pool=len(pool[g]),selected=len(picked),
                                  reasons=dict(Counter(c["reason"] for c in picked)),clips=len(counts)))
    return dict(schema="partial-transition-plan-v1",selected=selected,counts=detail,
                limit_per_source=limit,cap_per_clip=4,min_spacing_s=.25)


def freeze_session(doc,chosen,name):
    d={k:doc[k] for k in ("schema","mode","sha256","width","height","time_base","origin_pts","seed","seconds","stride")}
    d["game"]=name;d["selection"]="targeted-partial-transitions";d["labels"]={}
    by=defaultdict(list)
    for c in chosen:by[c["clip"]].append(c["frame"])
    d["clips"]=[]
    for i,targets in sorted(by.items()):
        c=doc["clips"][i]
        d["clips"].append(dict(file=c["file"],start_s=c["start_s"],source_pts=c["source_pts"],targets=sorted(targets)))
    return d


def validate_annotations(doc,expected_digest):
    if session_digest(doc)!=expected_digest:raise ValueError("Frozen session structure changed")
    tasks=[(i,j) for i,c in enumerate(doc["clips"]) for j in c["targets"]]
    labels=doc["labels"]
    if set(labels)!={str(i) for i in range(len(tasks))}:raise ValueError("Incomplete annotation")
    counts=Counter()
    for i,(ci,j) in enumerate(tasks):
        r=labels[str(i)];st=r["state"]
        if (r["clip"],r["clip_frame"],r["source_pts"])!=(ci,j,doc["clips"][ci]["source_pts"][j]):
            raise ValueError("Label timestamp mismatch")
        if st in ("visible","partial"):
            if not (0<=r["u"]<doc["width"] and 0<=r["v"]<doc["height"]):raise ValueError("Invalid point")
            if r.get("diameter") is not None and not 0<r["diameter"]<=max(doc["width"],doc["height"]):
                raise ValueError("Invalid size")
        elif st not in ("absent","occluded","unresolved") or any(r.get(k) is not None for k in ("u","v","diameter")):
            raise ValueError("Invalid state/value")
        counts[st]+=1
    return dict(counts)


def verify_clip(path,doc,ci,reference):
    import av
    ticks=doc["clips"][ci]["source_pts"];tb=Fraction(*doc["time_base"]);j=int(reference["frame"])
    if ticks[j]!=int(reference["source_pts"]):raise ValueError("Reference clock mismatch")
    with av.open(str(path)) as vid:
        st=vid.streams.video[0]
        if (st.codec_context.width,st.codec_context.height,st.frames)!=(doc["width"],doc["height"],len(ticks)) or vid.streams.audio:
            raise ValueError("Unexpected original clip geometry/audio")
        expected=round((ticks[j]-ticks[0])*tb/st.time_base)
        vid.seek(expected,stream=st)
        f=next(x for x in vid.decode(st) if x.pts>=expected)
        if f.pts!=expected or digest_bytes(f.to_ndarray(format="bgr24"))!=reference["array_sha256"]:
            raise ValueError("Reference frame parity mismatch")


def prepare(a):
    if file_sha(a.manifest)!=a.manifest_sha256:raise ValueError("Manifest pin mismatch")
    m=json.loads(a.manifest.read_text());groups=m["split_plan"]["development"]
    if set(groups)&set(m["split_plan"]["test"]):raise ValueError("Overlap")
    if file_sha(a.labels)!=m["inputs"]["labels.csv"]:raise ValueError("Native label pin mismatch")
    with a.labels.open(encoding="utf-8",newline="") as f:all_rows=list(csv.DictReader(f))
    rows=[r for r in all_rows if r["source"] in groups];docs={};pins={}
    for s in sorted({r["session"] for r in rows}):
        if not re.fullmatch(r"[\w-]+",s):raise ValueError("Invalid session path")
        p=(a.studio/s/"annotations.json").resolve()
        if not p.is_relative_to(a.studio.resolve()):raise ValueError("Invalid session path")
        pin=file_sha(p)
        if {r["annotation_sha256"] for r in rows if r["session"]==s}!={pin}:raise ValueError("Original annotation pin mismatch")
        docs[s]=json.loads(p.read_bytes());pins[s]=pin
    plan=choose_targets(rows,docs,groups)
    if [r["selected"] for r in plan["counts"]]!=[20,15,12]:raise ValueError("Unexpected frozen metadata draw")
    plan["input_pins"]=dict(manifest_sha256=a.manifest_sha256,labels_sha256=file_sha(a.labels),session_sha256=pins)
    a.out.mkdir(parents=True,exist_ok=False)
    receipt={}
    for g,game in enumerate((4,1,3)):
        chosen=[c for c in plan["selected"] if c["group"]==g];ses={c["session"] for c in chosen}
        if len(ses)!=1:raise ValueError("Need one source session per group")
        name=next(iter(ses));d=docs[name];new=freeze_session(d,chosen,f"Development game {game} - target review")
        dest=a.out/f"game-{game}";dest.mkdir()
        clip_receipts=[]
        for ci in sorted({c["clip"] for c in chosen}):
            clip=d["clips"][ci];filename=clip["file"]
            if Path(filename).name!=filename or not filename.endswith(".mp4"):raise ValueError("Invalid original clip")
            path=(a.studio/name/filename).resolve()
            if path.parent!=(a.studio/name).resolve():raise ValueError("Original clip escaped session")
            refs=[r for r in rows if r["session"]==name and d["labels"][str(int(r["sample"])-1)]["clip"]==ci]
            ref=min(refs,key=lambda r:int(r["frame"]))
            verify_clip(path,d,ci,ref)
            to=dest/filename;os.link(path,to)
            if not os.path.samefile(path,to):raise ValueError("Local clip link mismatch")
            st=path.stat()
            clip_receipts.append(dict(original_session=name,original_clip=ci,file=filename,
                                      source_pts=ref["source_pts"],reference_array_sha256=ref["array_sha256"],
                                      size=st.st_size,mtime_ns=st.st_mtime_ns))
        with (dest/"annotations.json").open("x",encoding="utf-8") as f:json.dump(new,f,indent=2,allow_nan=False)
        receipt[f"game-{game}"]=dict(session_digest=session_digest(new),count=len(chosen),clips=clip_receipts)
    with (a.out/"plan.json").open("x",encoding="utf-8") as f:json.dump(plan,f,indent=2)
    with (a.out/"receipt.json").open("x",encoding="utf-8") as f:json.dump(dict(plan_sha256=file_sha(a.out/"plan.json"),sessions=receipt),f,indent=2)
    print(json.dumps(dict(counts=plan["counts"],plan_sha256=file_sha(a.out/"plan.json"),receipt_sha256=file_sha(a.out/"receipt.json"))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True);a=sub.add_parser("prepare")
    for n in ("manifest","labels","studio","out"):a.add_argument("--"+n,type=Path,required=True)
    a.add_argument("--manifest-sha256",required=True)
    b=sub.add_parser("summarize");b.add_argument("--folder",type=Path,required=True)
    b.add_argument("--receipt-sha256",required=True);b.add_argument("--out",type=Path,required=True)
    q=p.parse_args()
    if q.mode=="prepare":prepare(q)
    else:
        if file_sha(q.folder/"receipt.json")!=q.receipt_sha256:raise ValueError("Receipt changed")
        r=json.loads((q.folder/"receipt.json").read_text())
        if file_sha(q.folder/"plan.json")!=r["plan_sha256"]:raise ValueError("Plan changed")
        result={}
        for name,info in r["sessions"].items():
            d=json.loads((q.folder/name/"annotations.json").read_text(encoding="utf8"))
            for c in info["clips"]:
                st=(q.folder/name/c["file"]).stat()
                if (st.st_size,st.st_mtime_ns)!=(c["size"],c["mtime_ns"]):raise ValueError("Clip changed")
            result[name]=validate_annotations(d,info["session_digest"])
        with q.out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
        print(json.dumps(result))


if __name__=="__main__":main()
