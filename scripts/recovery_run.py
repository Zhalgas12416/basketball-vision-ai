"""Compare bounded player recovery against the existing native-pixel timeline."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import cv2
import pyarrow as pa
import pyarrow.parquet as pq

from adapters.player_recovery import box, crop, recover, iou
from configs import player_recovery as cfg
from events.ball_player_association import sources
from identification.recovery_jersey import build_reader
from scripts.recovery_metrics import score
from scripts.timeline_run import peak_memory, records, write_csv


def load(args):
    frames = pq.read_table(args.run/"timeline.parquet").to_pylist()
    people = defaultdict(list)
    keys = set()
    first = frames[0]["frame_id"]
    for j,f in enumerate(frames):
        if f["frame_id"]!=first+j or f["clip_id"]!=frames[0]["clip_id"]:
            raise ValueError("Expected a continuous clip")
        f["size"] = args.size
    for p in pq.read_table(args.run/"players.parquet").to_pylist():
        fid,pid = p["frame_id"],p["temp_track_id"]
        if (fid,pid) in keys or not first<=fid<first+len(frames):
            raise ValueError("Duplicate or unmatched player")
        keys.add((fid,pid))
        f = frames[fid-first]
        if p["clip_id"]!=f["clip_id"] or abs(p["timestamp_s"]-f["timestamp_s"])>1e-6:
            raise ValueError("Misaligned observation")
        row = {k:p[k] for k in ("clip_id","frame_id","timestamp_s","temp_track_id","player_id",
                                 "team","x1","y1","x2","y2")}
        row.update(confidence=p["player_score"],original_id=p["player_id"],original_box=box(p),
                   provenance="DETECTED",reason="cached measurement",association_cost=None,
                   state="CONFIRMED",number_read=None,identity_confidence=None)
        people[fid].append(row)
    roles = Path("data/annotations")/(frames[0]["clip_id"]+"_roles.csv")
    for role in records(roles):
        if role["clip_id"]!=frames[0]["clip_id"] or role["role"]!="referee":
            raise ValueError("Wrong exclusion cache")
        for fid in range(max(first,int(role["first"])),min(first+len(frames),int(role["last"])+1)):
            frames[fid-first].setdefault("excluded",set()).add(role["temp_track_id"])
    return frames,people


def proposals(path):
    return {int(k):v for k,v in json.loads(path.read_text()).items()} if path.is_file() else {}


def replay(args):
    frames,people = load(args)
    cv2.setNumThreads(1)
    full = proposals(args.proposals/"full.json")
    region = proposals(args.proposals/"region.json")
    sam = proposals(args.sam) if args.sam else {}
    modes = [m for m in cfg.MODES if full or m not in ("weak","hungarian","kalman")]
    if sam:
        modes.append("sam")
    if args.mode not in modes or not region:
        raise ValueError("Missing requested proposal cache")
    reader = build_reader()
    active,output,logs = defaultdict(dict),defaultdict(list),defaultdict(list)
    timings = defaultdict(float)
    prev = None
    for f,image in zip(frames,sources(args.video,frames),strict=True):
        i = f["frame_id"]
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        for mode in modes:
            start = perf_counter()
            rows = recover(active[mode],f,people[i],full.get(i,[]),
                           (sam if mode=="sam" else region).get(i,[]),prev,gray,image,mode,logs[mode])
            timings[mode] += perf_counter()-start
            output[mode].extend(rows)
            if mode!=args.mode:
                continue
            start = perf_counter()
            for row in rows:
                if (not args.vlm and row["team"]!="A") or "#" in row["player_id"] or row["provenance"]=="PREDICTED":
                    continue
                part = crop(image,box(row))
                result = reader(part) if row["team"]=="A" else dict(number=None,confidence=0.,margin=0.,method="unread")
                row.update(number_read=result["number"],read_score=result["confidence"],
                           margin=result["margin"],method=result["method"])
                if result["number"] or args.vlm:
                    small = cv2.resize(part[:max(1,len(part)//2)],(20,24),interpolation=cv2.INTER_AREA)
                    row["signature"] = cv2.cvtColor(small,cv2.COLOR_BGR2GRAY).tobytes()
            timings["ocr"] += perf_counter()-start
        prev = gray
    return output,logs,dict(timings)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("video","run","out","proposals","labels","sam","vlm"):
        p.add_argument("--"+arg,type=Path,required=arg not in ("sam","vlm"))
    p.add_argument("--mode",choices=cfg.MODES+("sam",),default="combined")
    p.add_argument("--size",type=int,nargs=2,required=True)
    p.add_argument("--subject",required=True)
    p.add_argument("--review",type=int,nargs=2,required=True)
    p.add_argument("--skip-video",action="store_true")
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh output directory")
    return args


from identification.recovery_identity import resolve, contrast
from scripts.recovery_metrics import impact
from visualization.player_tracking_debug import render


def finish(args,output,logs,timing,elapsed):
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    truth = list(records(args.labels))
    usable = [r for r in truth if r["uncertainty"]!="high" and r["visibility"]!="occluded"]
    start,end = args.review
    subsets = {"review":[r for r in usable if r["subject"]==args.subject and start<=int(r["frame_id"])<=end],
               "all_marked":usable,"later":[r for r in usable if int(r["frame_id"])>end]}
    if not subsets["review"]:
        raise ValueError("No review annotations")
    tracking = []
    for mode,group in output.items():
        for part,reference in subsets.items():
            tracking.append(dict(mode=mode,part=part,association_seconds=timing[mode],
                                 rows=len(group),**score(group,reference)))
    write_csv(out/"tracking_comparison.csv",tracking)
    selected = output[args.mode]
    for r in selected:
        r.update(prior_id=r["player_id"],prior_team=r["team"])
    identity = []
    def evaluate(mode, rows):
        for part,reference in subsets.items():
            identity.append(dict(mode=mode,part=part,**score(rows,reference)))
    evaluate("baseline",output["baseline"])
    if args.vlm:
        vlm = {}
        for r in records(args.vlm):
            key = int(r["frame_id"]),r["temp_track_id"]
            if key in vlm:
                raise ValueError("Duplicate VLM crop")
            vlm[key] = r["number"] or None
        for policy in ("vlm","fallback"):
            copy = [dict(r) for r in selected]
            for r in copy:
                key = r["frame_id"],r["temp_track_id"]
                if "signature" in r and (policy=="vlm" or not r["number_read"]):
                    r.update(number_read=vlm.get(key),read_score=1.,method="vlm")
            resolve(copy)
            evaluate(policy,copy)
    for name,options in (("single",dict(minimum=1)),("two",dict(minimum=2)),
                         ("three",dict(minimum=3)),("five",dict(minimum=5)),
                         ("no_contrast_gate",dict(floor=0)),("no_visual_dedup",dict(distinct=False)),
                         ("equal_votes",dict(weighted=False))):
        resolve(selected,**options)
        evaluate(name,selected)
    links,conflicts = resolve(selected)
    evaluate("online",[dict(r,player_id=r["live_id"]) for r in selected])
    evaluate("retrospective",selected)
    write_csv(out/"identity_comparison.csv",identity)
    write_csv(out/"tracklet_associations.csv",links)
    log = [dict(frame_id=i,temp_track_id=p,state=s,reason=r) for i,p,s,r in logs[args.mode]]
    evidence = []
    seen = set()
    grouped = defaultdict(list)
    for row in selected:
        key = row["frame_id"],row["player_id"]
        if key in seen:
            raise ValueError("Simultaneous identity assignment")
        seen.add(key)
        row["contrast"] = contrast(row) if row["number_read"] else None
        row.pop("signature",None)
        log.append({k:row[k] for k in ("frame_id","temp_track_id","state","reason","association_cost","confidence")})
        evidence.append({k:row.get(k) for k in ("clip_id","frame_id","timestamp_s","temp_track_id","team",
                         "prior_team","prior_id","method","number_read","read_score","margin","vote","contrast",
                         "live_id","player_id","identity_confidence")})
        grouped[row["frame_id"]].append(row)
    write_csv(out/"identity_evidence.csv",evidence)
    write_csv(out/"player_recovery_log.csv",sorted(log,key=lambda r:(r["frame_id"],r["temp_track_id"])))
    def parquet(name,rows):
        keys = dict.fromkeys(k for r in rows for k in r)
        pq.write_table(pa.table({k:[r.get(k) for r in rows] for k in keys}),out/name)
    parquet("player_tracks_improved.parquet",selected)
    parquet("player_identity_timeline.parquet",evidence)
    def audit():
        for r in truth:
            fid = int(r["frame_id"])
            ref = [float(r[k]) for k in ("x1","y1","x2","y2")]
            group = grouped.get(fid,[])
            best = max(group,key=lambda p:iou(ref,box(p)),default=None)
            overlap = iou(ref,box(best)) if best else 0.
            direct = max((iou(ref,p["original_box"]) for p in group if p["original_box"]),default=0.)
            yield dict(frame_id=fid,subject=r["subject"],visibility=r["visibility"],
                       original_iou=direct,improved_iou=overlap,
                       track=best["temp_track_id"] if overlap>=.5 else None,
                       identity=best["player_id"] if overlap>=.5 else None,
                       source=best["provenance"] if overlap>=.5 else "MISSING")
    write_csv(out/"tracking_failure_audit.csv",list(audit()))
    control = impact(out,selected,truth,run=args.run)
    tick = perf_counter()
    if not args.skip_video:
        render(args.video,out,selected,truth,start,end,args.subject)
    report = dict(mode=args.mode,frames=len(grouped),rows=len(selected),timing_s=timing,
                  proposal_costs=[json.loads(p.read_text()) for p in args.proposals.glob("*_timing.json")],
                  trial_s=elapsed,render_s=perf_counter()-tick,
                  process_peak_mib=peak_memory(),cuda_mib=0,conflicts=conflicts,
                  tracking=tracking,identity=identity,control=control)
    (out/"tracking_metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(out,len(selected),identity[-3])


if __name__=="__main__":
    args = arguments()
    start = perf_counter()
    runs,logs,timing = replay(args)
    finish(args,runs,logs,timing,perf_counter()-start)
