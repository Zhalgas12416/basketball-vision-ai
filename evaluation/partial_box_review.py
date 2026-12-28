"""Prepare and review precise visible-ball boxes from completed C.2AF sessions.

Local-only, no detector inference. The drag diameter proposes a rectangle,
never ground truth. Accept/edit/reject each box explicitly in Studio.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
from math import ceil, floor, isfinite
from pathlib import Path
import re

import numpy as np

from evaluation.hard_negative_queue import digest_bytes, file_sha
from evaluation.partial_transition_sessions import validate_annotations, verify_clip
from evaluation.box_proposals import bounded

GAMES = ("game-3", "game-1", "game-4")
COUNTS = (12, 15, 20)
POSITIVE_COUNTS = (9, 11, 18)


def proposal(u, v, diameter):
    if not all(isfinite(x) for x in (u, v, diameter)) or not (
        0 <= u < 1920 and 0 <= v < 1080 and 0 < diameter <= 1920
    ):
        raise ValueError("Invalid native point or diameter")
    h = diameter / 2
    box = bounded([floor(u-h), floor(v-h), ceil(u+h), ceil(v+h)])
    if box is None:
        raise ValueError("Empty native proposal")
    return box


def select_rows(game, doc):
    if (doc["width"],doc["height"]) != (1920,1080):
        raise ValueError("Expected native 1920x1080")
    tb = Fraction(*doc["time_base"])
    rows = []
    for key, r in sorted(doc["labels"].items(), key=lambda kv:int(kv[0])):
        if r["state"] not in ("visible","partial"):
            continue
        ci, j, tick = (r["clip"],r["clip_frame"],r["source_pts"])
        if doc["clips"][ci]["source_pts"][j] != tick:
            raise ValueError("Native timestamp mismatch")
        u,v,d = float(r["u"]),float(r["v"]),float(r["diameter"])
        proposal(u,v,d)
        rows.append(dict(split="dev",source=doc["sha256"],game=game,clip=ci,
                         frame=j,source_pts=tick,pts=float((tick-doc["origin_pts"])*tb),
                         u=u,v=v,diameter=d,state=r["state"],label_id=key))
    return rows


def load_review_image(root, row):
    name=row["image_file"]
    if not re.fullmatch(r"\d{3}\.npy",name):
        raise ValueError("Unsafe image name")
    path=(root/name).resolve()
    if path.parent != root.resolve():
        raise ValueError("Image escaped review directory")
    a=np.load(path,allow_pickle=False)
    if a.shape!=(1080,1920,3) or a.dtype!=np.uint8 or digest_bytes(a)!=row["array_sha256"]:
        raise ValueError("Review image changed")
    return a


def decode_frame(path, doc, ci, j):
    import av
    ticks=doc["clips"][ci]["source_pts"]
    tb=Fraction(*doc["time_base"])
    with av.open(str(path)) as vid:
        s=vid.streams.video[0]
        if (s.codec_context.width,s.codec_context.height,s.frames)!=(1920,1080,len(ticks)) or vid.streams.audio:
            raise ValueError("Native clip geometry/audio")
        expected=Fraction(ticks[j]-ticks[0])*tb/s.time_base
        if expected.denominator!=1:
            raise ValueError("Nonintegral native clip tick")
        vid.seek(int(expected),stream=s)
        f=next(x for x in vid.decode(s) if x.pts>=expected)
        if f.pts!=expected or f.time_base!=s.time_base:
            raise ValueError("Native decode timestamp mismatch")
        return f.to_ndarray(format="bgr24")


def write_json(path, value):
    with path.open("x",encoding="utf8") as f:
        json.dump(value,f,indent=2,allow_nan=False)


def prepare(folder, receipt_pin, label_pins, out):
    if file_sha(folder/"receipt.json")!=receipt_pin:
        raise ValueError("Original receipt pin mismatch")
    receipt=json.loads((folder/"receipt.json").read_bytes())
    if file_sha(folder/"plan.json")!=receipt["plan_sha256"]:
        raise ValueError("Original plan changed")
    plan=json.loads((folder/"plan.json").read_bytes())
    if set(receipt["sessions"])!=set(GAMES) or len(label_pins)!=len(GAMES):
        raise ValueError("Unexpected source sessions")
    data=[];keys=set();sources=set()
    for game,n,npos,pin,group in zip(GAMES,COUNTS,POSITIVE_COUNTS,label_pins,(2,1,0)):
        info=receipt["sessions"][game]
        p=folder/game/"annotations.json"
        if file_sha(p)!=pin or info["count"]!=n:
            raise ValueError("Completed label pin/count mismatch")
        d=json.loads(p.read_bytes())
        counts=validate_annotations(d,info["session_digest"])
        if sum(counts.values())!=n or d["sha256"] in sources:
            raise ValueError("Source count/identity mismatch")
        sources.add(d["sha256"])
        expected={c["source_pts"] for c in plan["selected"] if c["group"]==group}
        actual={c["source_pts"][j] for c in d["clips"] for j in c["targets"]}
        if expected!=actual or len(actual)!=n:
            raise ValueError("Frozen target times changed")
        clips={c["file"]:c for c in info["clips"]}
        if len(clips)!=len(d["clips"]):
            raise ValueError("Unexpected clip count")
        for ci,c in enumerate(d["clips"]):
            name=c["file"]
            if Path(name).name!=name or not name.endswith(".mp4"):
                raise ValueError("Unsafe clip name")
            q=folder/game/name;r=clips[name];st=q.stat()
            if (st.st_size,st.st_mtime_ns)!=(r["size"],r["mtime_ns"]):
                raise ValueError("Frozen clip changed")
            reference={"frame":c["source_pts"].index(int(r["source_pts"])),
                       "source_pts":r["source_pts"],"array_sha256":r["reference_array_sha256"]}
            verify_clip(q,d,ci,reference)
        rows=select_rows(game,d)
        if len(rows)!=npos:
            raise ValueError("Positive count mismatch")
        for row in rows:
            key=(row["source"],row["source_pts"])
            if key in keys:
                raise ValueError("Duplicate source timestamp")
            keys.add(key);data.append((row,d))
    out.mkdir(parents=True,exist_ok=False)
    items=[]
    for i,(row,d) in enumerate(data):
        ci,j=row["clip"],row["frame"]
        a=decode_frame(folder/row["game"]/d["clips"][ci]["file"],d,ci,j)
        name=f"{i:03}.npy"
        row.update(image_file=name,array_sha256=digest_bytes(a))
        np.save(out/name,a,allow_pickle=False)
        load_review_image(out,row)
        items.append({"row":row,"method":"unverified-diameter","box":proposal(row["u"],row["v"],row["diameter"])})
    write_json(out/"queue.json",items)
    rec={"schema":"partial-box-review-v1","source_receipt_sha256":receipt_pin,
         "source_labels_sha256":dict(zip(GAMES,label_pins)),
         "queue_sha256":file_sha(out/"queue.json"),"count":len(items),
         "states":dict(Counter(x["row"]["state"] for x in items))}
    write_json(out/"receipt.json",rec)
    return dict(rec,receipt_sha256=file_sha(out/"receipt.json"))


def verify_package(root, pin):
    if file_sha(root/"receipt.json")!=pin:
        raise ValueError("Review receipt changed")
    r=json.loads((root/"receipt.json").read_bytes())
    if r["schema"]!="partial-box-review-v1" or file_sha(root/"queue.json")!=r["queue_sha256"]:
        raise ValueError("Review queue changed")
    items=json.loads((root/"queue.json").read_bytes())
    if len(items)!=r["count"] or len(items)!=sum(POSITIVE_COUNTS):
        raise ValueError("Unexpected review count")
    if dict(Counter(x["row"]["state"] for x in items))!=r["states"]:
        raise ValueError("Unexpected review states")
    seen=set()
    for i,item in enumerate(items):
        row=item["row"];key=(row["source"],row["source_pts"])
        if (row["split"]!="dev" or row["game"] not in GAMES or row["state"] not in ("visible","partial")
            or key in seen or row["image_file"]!=f"{i:03}.npy"
            or item["box"]!=proposal(row["u"],row["v"],row["diameter"])):
            raise ValueError("Invalid frozen review item")
        seen.add(key);load_review_image(root,row)
    return items,r


def check_reviews(items, doc, queue_pin):
    if doc["schema"]!="ball.box.review.1" or doc["queue_sha256"]!=queue_pin:
        raise ValueError("Review queue identity mismatch")
    records=doc["reviews"]
    if set(records)!={str(i) for i in range(len(items))}:
        raise ValueError("Incomplete review")
    accepted=[];counts=Counter();groups=Counter()
    for i,item in enumerate(items):
        r=records[str(i)];row=item["row"];status=r["decision"];box=r.get("xyxy")
        if (row["source"],row["source_pts"])!=(r["source"],r["source_pts"]):
            raise ValueError("Mismatched review identity")
        if status=="accepted":
            if not isinstance(box,list) or len(box)!=4 or any(type(x)!=int for x in box) or bounded(box)!=box:
                raise ValueError("Invalid accepted box")
            accepted.append(dict(row,xyxy=box))
        elif status not in ("uncertain","rejected") or box is not None:
            raise ValueError("Invalid review decision")
        counts[status]+=1;groups[(row["game"],row["state"],status)]+=1
    return {"counts":dict(counts),"by_group":[dict(game=g,state=s,decision=d,count=n) for (g,s,d),n in sorted(groups.items())],"accepted":accepted}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    p=sub.add_parser("prepare");p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--receipt-sha256",required=True);p.add_argument("--label-sha256",nargs=3,required=True)
    p.add_argument("--out",type=Path,required=True)
    for mode in ("check","review","summarize"):
        p=sub.add_parser(mode);p.add_argument("--folder",type=Path,required=True)
        p.add_argument("--receipt-sha256",required=True)
        if mode=="summarize":p.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    if a.mode=="prepare":
        print(json.dumps(prepare(a.folder,a.receipt_sha256,a.label_sha256,a.out)))
        return
    items,r=verify_package(a.folder,a.receipt_sha256)
    if a.mode=="check":
        print(json.dumps(dict(count=len(items),states=r["states"],queue_sha256=r["queue_sha256"])))
    elif a.mode=="review":
        import tkinter as tk
        from evaluation.annotation_studio import Studio
        from evaluation.box_review import Review
        root=tk.Tk();app=Studio(root)
        Review(app,a.folder,image_loader=lambda row:load_review_image(a.folder,row))
        root.mainloop()
    else:
        p=a.folder/"reviews.json";doc=json.loads(p.read_bytes())
        report=check_reviews(items,doc,r["queue_sha256"])
        report["review_sha256"]=file_sha(p)
        write_json(a.out,report)
        print(json.dumps(dict(counts=report["counts"],by_group=report["by_group"])))


if __name__=="__main__":
    main()
