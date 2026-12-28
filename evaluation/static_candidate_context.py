"""Exploratory static-candidate evidence from previously cached development frames.

No model run, no track/production changes. Missing neighboring proposals
and failed camera registration are abstentions, not ball absence.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

import cv2
import numpy as np

from evaluation.active_ball_role import RoleStore
from evaluation.hard_negative_queue import file_sha,digest_bytes


def select_neighbors(rows,i):
    r=rows[i];t=float(r["pts"])
    candidates=[(float(x["pts"])-t,j) for j,x in enumerate(rows)
                if x["source"]==r["source"] and x["clip"]==r["clip"] and .15<=abs(float(x["pts"])-t)<=2.]
    before=sorted((x for x in candidates if x[0]<0),key=lambda x:(abs(x[0]),x[1]))
    after=sorted((x for x in candidates if x[0]>0),key=lambda x:(abs(x[0]),x[1]))
    return [x[0][1] for x in (before,after) if x]


def register(source,target,point):
    """Map neighboring image coordinates to current image background geometry."""
    if source.shape!=target.shape or source.ndim!=3:raise ValueError("Shape mismatch")
    gray1=cv2.cvtColor(source,cv2.COLOR_BGR2GRAY)
    gray2=cv2.cvtColor(target,cv2.COLOR_BGR2GRAY)
    mask=np.full(gray2.shape,255,np.uint8)
    cv2.circle(mask,tuple(round(v) for v in point),80,0,-1)
    orb=cv2.ORB_create(nfeatures=1800)
    k1,d1=orb.detectAndCompute(gray1,None);k2,d2=orb.detectAndCompute(gray2,mask)
    if d1 is None or d2 is None or min(len(d1),len(d2))<25:return None
    matches=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1,d2,k=2)
    good=[pair[0] for pair in matches if len(pair)==2 and pair[0].distance<.75*pair[1].distance]
    if len(good)<25:return None
    a=np.float32([k1[m.queryIdx].pt for m in good]);b=np.float32([k2[m.trainIdx].pt for m in good])
    cv2.setRNGSeed(5729)
    H,inliers=cv2.findHomography(a,b,cv2.RANSAC,3.0)
    if H is None or inliers is None or not np.isfinite(H).all():return None
    sel=inliers.ravel().astype(bool);n=int(sel.sum())
    if n<25 or n/len(good)<.35:return None
    proj=cv2.perspectiveTransform(a[sel,None,:],H)[:,0,:]
    error=float(np.median(np.linalg.norm(proj-b[sel],axis=1)))
    if not np.isfinite(error) or error>3:return None
    return H,dict(inliers=n,ratio=n/len(good),median_error=error)


def nearest(hits,H,target):
    points=[h[:2] for h in hits if h is not None and len(h)==3 and np.isfinite(h).all()
            and h[2]>=.05 and 0<=h[0]<=1920 and 0<=h[1]<=1080]
    if not points:return None
    coords=cv2.perspectiveTransform(np.asarray(points,np.float32)[:,None,:],H)[:,0,:]
    if not np.isfinite(coords).all():return None
    return float(np.linalg.norm(coords-np.asarray(target),axis=1).min())


def static_evidence(rows):
    if len(rows)!=2 or not rows[0]["dt"]<0<rows[1]["dt"] or rows[1]["dt"]-rows[0]["dt"]<.5:
        return "insufficient"
    if any(r["distance"] is None for r in rows):
        return "insufficient"
    return "static" if max(r["distance"] for r in rows)<=16 else "not_static"


def patch_similarity(source,target,H,point):
    x,y=(round(v) for v in point)
    h,w=target.shape[:2];radius=12;margin=4
    if x-radius-margin<0 or y-radius-margin<0 or x+radius+margin>=w or y+radius+margin>=h:
        return None
    a=cv2.cvtColor(target,cv2.COLOR_BGR2GRAY)
    b=cv2.cvtColor(source,cv2.COLOR_BGR2GRAY)
    warped=cv2.warpPerspective(b,H,(w,h),flags=cv2.INTER_LINEAR)
    valid=cv2.warpPerspective(np.ones(b.shape,np.uint8),H,(w,h),flags=cv2.INTER_NEAREST)
    tpl=a[y-radius:y+radius+1,x-radius:x+radius+1]
    roi=warped[y-radius-margin:y+radius+margin+1,x-radius-margin:x+radius+margin+1]
    if tpl.std()<8 or not valid[y-radius-margin:y+radius+margin+1,x-radius-margin:x+radius+margin+1].all():
        return None
    values=cv2.matchTemplate(roi,tpl,cv2.TM_CCOEFF_NORMED)
    if not np.isfinite(values).all():return None
    _,v,_,loc=cv2.minMaxLoc(values)
    return dict(ncc=float(v),shift=float(np.linalg.norm(np.array(loc)-margin)))


def visual_evidence(rows):
    if len(rows)!=2 or not rows[0]["dt"]<0<rows[1]["dt"] or rows[1]["dt"]-rows[0]["dt"]<.5:
        return "insufficient"
    if any(r.get("visual") is None for r in rows):return "insufficient"
    return "static" if all(r["visual"]["ncc"]>=.85 and r["visual"]["shift"]<=4 for r in rows) else "not_static"


def load_frame(row,root):
    if not re.fullmatch(r"[\w-]+",row["clip"]) or not re.fullmatch(r"\d+",row["frame"]):
        raise ValueError("Invalid array path")
    p=(root/row["clip"]/(row["frame"]+".npy")).resolve()
    if not p.is_relative_to(root.resolve()):raise ValueError("Invalid array path")
    a=np.load(p,allow_pickle=False)
    if a.shape!=(1080,1920,3) or a.dtype!=np.uint8 or digest_bytes(a)!=row["array_sha256"]:
        raise ValueError("Native frame hash mismatch")
    return a


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("role-folder","manifest","labels","raw","complete","arrays","out"):p.add_argument("--"+n,type=Path,required=True)
    for n in ("panel-sha256","receipt-sha256","role-review-sha256","manifest-sha256","complete-sha256"):
        p.add_argument("--"+n,required=True)
    a=p.parse_args()
    s=RoleStore(a.role_folder,a.panel_sha256,a.receipt_sha256)
    if not s.done or file_sha(s.final)!=a.role_review_sha256:raise ValueError("Role review pin mismatch")
    if file_sha(a.manifest)!=a.manifest_sha256 or file_sha(a.complete)!=a.complete_sha256:
        raise ValueError("Manifest/collector pin mismatch")
    m=json.loads(a.manifest.read_text());complete=json.loads(a.complete.read_text())
    if file_sha(a.labels)!=m["inputs"]["labels.csv"] or file_sha(a.raw)!=complete["raw_sha256"]:
        raise ValueError("Collector pins mismatch")
    with a.labels.open(encoding="utf-8",newline="") as f:rows=list(csv.DictReader(f))
    raw=[json.loads(line) for line in a.raw.read_text().splitlines()]
    if not len(rows)==len(raw)==complete["count"]:raise ValueError("Collector row mismatch")
    dev=set(m["split_plan"]["development"]);test=set(m["split_plan"]["test"])
    if dev&test:raise ValueError("Source split overlap")
    features=[]
    for c in s.cases:
        i=c["row"];r=rows[i]
        if (r["source"] not in dev or r["source"]!=c["source"] or r["array_sha256"]!=c["array_sha256"]
                or any(str(r[k])!=str(c[k]) for k in ("clip","frame"))):
            raise ValueError("Role row mismatch")
        if (str(raw[i][0]),str(raw[i][1]))!=(r["clip"],r["frame"]):raise ValueError("Raw row mismatch")
        top=max((h for h in raw[i][2] if h is not None),key=lambda h:h[2])
        if list(top[:2])!=c["point"] or top[2]!=c["score"]:raise ValueError("Original nomination mismatch")
        target=load_frame(r,a.arrays);neighbors=[]
        for j in select_neighbors(rows,i):
            q=rows[j]
            if q["source"]!=r["source"] or q["clip"]!=r["clip"] or (str(raw[j][0]),str(raw[j][1]))!=(q["clip"],q["frame"]):
                raise ValueError("Neighbor identity mismatch")
            source=load_frame(q,a.arrays);reg=register(source,target,c["point"])
            item=dict(dt=float(q["pts"])-float(r["pts"]),distance=None,registration=None,visual=None)
            if reg is not None:
                H,quality=reg;item["registration"]=quality;item["distance"]=nearest(raw[j][2],H,c["point"])
                item["visual"]=patch_similarity(source,target,H,c["point"]);item["homography"]=H.tolist()
            neighbors.append(item)
        features.append(dict(id=c["id"],score=c["score"],neighbors=neighbors,evidence=static_evidence(neighbors),visual_evidence=visual_evidence(neighbors)))
    # The role labels are not consulted until all fixed features are produced.
    summaries={};visual={};combined={}
    for k,th in (("all",0.),("at_035",.35),("at_042",.42)):
        data=Counter((s.decisions[x["id"]],x["evidence"]) for x in features if x["score"]>=th)
        summaries[k]=[dict(role=r,evidence=e,count=v) for (r,e),v in sorted(data.items())]
        vis=Counter((s.decisions[x["id"]],x["visual_evidence"]) for x in features if x["score"]>=th)
        visual[k]=[dict(role=r,evidence=e,count=v) for (r,e),v in sorted(vis.items())]
        combo=Counter((s.decisions[x["id"]],x["evidence"],x["visual_evidence"]) for x in features if x["score"]>=th)
        combined[k]=[dict(role=r,proposal=e,appearance=w,count=v) for (r,e,w),v in sorted(combo.items())]
    result=dict(scope="Exploratory selected role sample; static evidence is not an authorized rejection rule",
                panel_sha256=a.panel_sha256,role_review_sha256=a.role_review_sha256,
                summaries=summaries,visual=visual,combined=combined,features=features)
    with a.out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(dict(proposal=summaries,visual=visual,combined=combined)))


if __name__=="__main__":main()
