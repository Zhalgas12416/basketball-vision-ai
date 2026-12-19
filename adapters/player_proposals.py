"""Offline YOLOX person proposals in original pixels, before and after NMS."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import av
import cv2
import numpy as np
import pyarrow.parquet as pq

from adapters import yolox
from configs import config


def person_boxes(raw, size, resized, threshold=.03):
    """Decode (1,8400,85) into unsuppressed (K,5) rows x1,y1,x2,y2,score."""
    if raw.shape != (1,8400,85) or not np.isfinite(raw).all():
        raise ValueError("Invalid YOLOX tensor")
    p = raw[0]
    scores = p[:,4]*p[:,5]
    keep = (scores >= threshold) & (p[:,5:].argmax(axis=1) == 0)
    scale = yolox.STRIDES[keep]*(np.array(size)/resized)
    center = (p[keep,:2]+yolox.GRID[keep])*scale
    half = np.exp(p[keep,2:4].clip(-16,16))*scale/2
    lo = (center-half).clip(0,size)
    hi = (center+half).clip(0,size)
    valid = ((hi-lo)>=1).all(axis=1)
    return np.column_stack((lo,hi,scores[keep]))[valid]


def suppress(boxes, iou=config.NMS_IOU):
    if not len(boxes):
        return []
    rects = boxes[:,:4].copy()
    rects[:,2:] -= rects[:,:2]
    ids = cv2.dnn.NMSBoxes(rects.tolist(),boxes[:,4].tolist(),0.,iou)
    return [boxes[i].tolist() for i in ids]


def infer(net, rgb, region):
    x,y,r,b = region
    w,h = r-x,b-y
    ratio = 640/max(w,h)
    rw,rh = max(1,round(w*ratio)),max(1,round(h*ratio))
    square = np.full((640,640,3),114,np.uint8)
    square[:rh,:rw] = cv2.resize(rgb[y:b,x:r],(rw,rh))
    net.setInput(cv2.dnn.blobFromImage(square))
    result = person_boxes(net.forward(),(w,h),(rw,rh))
    return result + [x,y,x,y,0]


def center_region(boxes,w,h):
    """Focus a native crop on the median observed player, without a target ID."""
    if not boxes:
        return 0,0,w,h
    x,y,r,b = np.asarray(boxes).T
    side = min(w,h,max(640,round(3.5*np.median(b-y))))
    l = max(0,min(w-side,round(np.median((x+r)/2)-side/2)))
    t = max(0,min(h-side,round(np.median((y+b)/2)-side/2)))
    return l,t,l+side,t+side


def run(video,cache,out,mode,first,last):
    start = perf_counter()
    out.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(4)
    net = yolox._network()
    times = {}
    people = {}
    for row in pq.read_table(cache/"tracks.parquet").to_pylist():
        i = row["frame_id"]
        times[i] = row["timestamp_s"]
        if row["label"]=="player":
            people.setdefault(i,[]).append(row["bbox_xyxy"])
    raw, kept, regions = {},{},{}
    elapsed = 0.
    with av.open(str(video)) as src:
        stream = src.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        for i,frame in enumerate(src.decode(stream)):
            if i == 0:
                origin = frame.time
            if i < first:
                continue
            if i > last:
                break
            if abs(frame.time-origin-times[i])>1e-6:
                raise ValueError("Wrong presentation time")
            w,h = frame.width,frame.height
            region = center_region(people.get(i),w,h) if mode=="region" else (0,0,w,h)
            rgb = cv2.cvtColor(frame.to_ndarray(format="bgr24"),cv2.COLOR_BGR2RGB)
            tick = perf_counter()
            boxes = infer(net,rgb,region)
            kept[i] = suppress(boxes)
            elapsed += perf_counter()-tick
            regions[i] = region
            raw[i] = boxes.tolist()
            if len(raw)%50 == 0:
                print(mode,i,perf_counter()-start,flush=True)
    if len(kept)!=last-first+1:
        raise ValueError("Unexpected video end")
    for suffix,data in [("",kept),("_raw",raw),("_regions",regions)]:
        (out/(mode+suffix+".json")).write_text(json.dumps(data))
    result = dict(first=first,last=last,inference_s=elapsed,total_s=perf_counter()-start)
    (out/(mode+"_timing.json")).write_text(json.dumps(result))
    print(result,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    parser.add_argument("cache",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("mode",choices=["full","region"])
    parser.add_argument("first",type=int)
    parser.add_argument("last",type=int)
    run(**vars(parser.parse_args()))
