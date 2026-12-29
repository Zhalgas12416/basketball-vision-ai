"""Offline cached fixed-camera court and occupancy replay; never runs inference."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np

META = ("source_sha", "clip_id", "camera_id", "raster")
RULE = "C2BL court +/-0.5 box height; C2BN static far edge: 10 frames, 12s, IoU .5, displacement .25 min height, height ratio .75"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(v):
    return type(v) in (int, float) and math.isfinite(v)


def digest(v):
    return isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) is not None


def metadata(obj):
    require(isinstance(obj, dict), "Expected object")
    require(digest(obj.get("source_sha")), "Source SHA256 required")
    for k in ("clip_id", "camera_id"):
        require(isinstance(obj.get(k), str) and bool(obj[k].strip()), f"Missing {k}")
    size = obj.get("raster")
    require(isinstance(size, list) and len(size)==2 and all(type(x)==int and x>0 for x in size), "Invalid raster")
    return {k: obj[k] for k in META}


def cross(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def geometry(g):
    meta=metadata(g)
    require(g.get("fixed_camera") is True and digest(g.get("reference_sha")), "Explicit fixed camera and reference SHA required")
    w,h=meta["raster"]

    def point(p):
        require(isinstance(p,list) and len(p)==2 and all(number(v) for v in p), "Invalid point")
        require(0<=p[0]<=w and 0<=p[1]<=h, "Point outside raster")
        return tuple(p)

    polygon=g.get("polygon")
    require(isinstance(polygon,list) and len(polygon)>=3, "Invalid polygon")
    poly=[point(p) for p in polygon]
    require(len(set(poly))==len(poly), "Duplicate vertices")
    # Every non-edge vertex must lie strictly on the same side of every edge.
    # This excludes concave, collinear and self-intersecting contours.
    signs=[]
    for i,a in enumerate(poly):
        j=(i+1)%len(poly)
        for k,c in enumerate(poly):
            if k not in (i,j): signs.append(cross(a,poly[j],c))
    require(all(v>0 for v in signs) or all(v<0 for v in signs), "Polygon must be strictly convex and ordered")
    edge=g.get("far_edge")
    require(isinstance(edge,list) and len(edge)==2, "Far edge required")
    a,b=map(point,edge)
    require(any({a,b}=={p,poly[(i+1)%len(poly)]} for i,p in enumerate(poly)), "Far edge must be polygon edge")
    mid=tuple(sum(p[i] for p in poly)/len(poly) for i in (0,1))
    orientation=1 if cross(a,b,mid)>0 else -1
    length=math.dist(a,b)
    require(length>0, "Degenerate far edge")
    return np.asarray(poly,dtype=np.float32), a,b,orientation,length


def cache_rows(c, meta):
    require(metadata(c)==meta, "Source, clip, camera or raster mismatch")
    rows=c.get("rows")
    require(isinstance(rows,list) and bool(rows), "Empty cache")
    last_n,last_t=-1,-1
    w,h=meta["raster"]
    for row in rows:
        require(isinstance(row,dict), "Expected row object")
        n,t=row.get("n"),row.get("t")
        require(type(n)==int and n>=0 and n>last_n and number(t) and t>=0 and t>last_t, "Invalid or unordered frame identity/time")
        last_n,last_t=n,t
        require(isinstance(row.get("boxes"),list), "Missing detections")
        for entry in row["boxes"]:
            require(isinstance(entry,list) and len(entry)==2, "Expected [box,score]")
            box,score=entry
            require(isinstance(box,list) and len(box)==4 and all(number(x) for x in box), "Invalid box")
            l,y,r,b=box
            require(0<=l<r<=w and 0<=y<b<=h and number(score) and 0<=score<=1, "Box/score outside raster/range")
    return rows


def height(box):
    return box[3]-box[1]


def foot(box):
    return ((box[0]+box[2])/2,box[3])


def iou(a,b):
    overlap=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return overlap/(height(a)*(a[2]-a[0])+height(b)*(b[2]-b[0])-overlap)


def replay(g,context,target,mode):
    meta=metadata(g)
    poly,a,b,orient,length=geometry(g)
    ctx=cache_rows(context,meta)
    tgt=cache_rows(target,meta)
    require(mode in ("in_sample","temporal_transfer"), "Invalid replay mode")
    if mode=="in_sample":
        require(ctx==tgt, "In-sample mode requires identical rows")
    else:
        require(not {r["n"] for r in ctx}&{r["n"] for r in tgt}, "Frame overlap between context and target")
        require(not {r["t"] for r in ctx}&{r["t"] for r in tgt}, "Timestamp overlap between context and target")
        # All IDs together must follow the same source time ordering.
        ordered=sorted(ctx+tgt,key=lambda r:r["n"])
        require(all(x["t"]<y["t"] for x,y in zip(ordered,ordered[1:])), "Cross-cache frame/time order mismatch")

    def court(box):
        return cv2.pointPolygonTest(poly,foot(box),True)>=-.5*height(box)

    def near_far(box):
        return orient*cross(a,b,foot(box))/length<=.5*height(box)

    def matches(box,other):
        h1,h2=height(box),height(other)
        return (min(h1,h2)>=.75*max(h1,h2)
                and math.dist(foot(box),foot(other))<=.25*min(h1,h2)
                and iou(box,other)>=.5)

    occupancy=[(row["t"],[box for box,_ in row["boxes"] if court(box) and near_far(box)]) for row in ctx]
    output=[]
    for row in tgt:
        court_ids=[]; kept=[]; reasons=[]
        for i,(box,_) in enumerate(row["boxes"]):
            if not court(box):
                reasons.append("court_outside")
                continue
            court_ids.append(i)
            if near_far(box):
                hits=[t for t,boxes in occupancy if any(matches(box,c) for c in boxes)]
                if len(hits)>=10 and hits[-1]-hits[0]>=12-1e-9:
                    reasons.append("static_far_sideline")
                    continue
            kept.append(i)
            reasons.append("kept")
        output.append(dict(row,court=court_ids,static=kept,reasons=reasons))
    return dict(meta,mode=mode,offline_noncausal=True,geometry_reference_sha=g["reference_sha"],
                rule=RULE,context_frames=len(ctx),rows=output)


def run(geometry_path,context_path,target_path,output_path,mode):
    raw=[Path(p).read_bytes() for p in (geometry_path,context_path,target_path)]
    result=replay(*(json.loads(b) for b in raw),mode)
    result["input_sha256"]={k:hashlib.sha256(b).hexdigest() for k,b in zip(("geometry","context","target"),raw)}
    with Path(output_path).open("x",encoding="utf-8") as f:
        json.dump(result,f,allow_nan=False,sort_keys=True)
        f.write("\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("geometry","context","target","output"):
        p.add_argument(arg,type=Path)
    p.add_argument("--mode",required=True,choices=["in_sample","temporal_transfer"])
    a=p.parse_args()
    run(a.geometry,a.context,a.target,a.output,a.mode)
