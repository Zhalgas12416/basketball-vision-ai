"""C2BF: frozen, additive close-range shot review on unseen synthetic seeds."""
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
import tarfile

import pyarrow.parquet as pq
from evaluation import c2bd as d, c2be as b
from events.basketball_events import FLIGHT_STATES, CONTROL_STATES, recognize_events
from geometry.moving_camera import rim_segments
from evaluation.event_replay import align

OUT = Path("runs/c2bf")
IDS = ("test_clip_0230010", "test_clip_0240003", "test_clip_0240008", "test_clip_0240015")
ARCHIVE_SHA = "2fc7412212d16c18f79d1562da90870cb7bbce8b7b22b0d0a4ae15c2d02a041e"
INDEX_SHA = "7024897f45d62bb2d75946dbf17aa3078c98f9dd237f9e463ab7910e9d64524e"
FREEZE_SHA = "f1b9e860150213c16aea223f66b54dccf0ac65ed01f63c6ae266a5bbc67d0000"


def measured(row):
    return row.get("ball_u") is not None and row.get("ball_v") is not None


def overlaps(a, b):
    return a["start_frame_id"] <= b["end_frame_id"] and b["start_frame_id"] <= a["end_frame_id"]


def close_candidates(segment, rim):
    left, top, right, bottom = rim
    w = right - left
    cx, cy = (left + right) / 2, (top + bottom) / 2
    for i, start in enumerate(segment[:-1]):
        if start["state"] not in CONTROL_STATES or not start.get("controller") or not measured(start):
            continue
        x, y = start["ball_u"], start["ball_v"]
        if abs(x-cx) > 2.5*w or not -1.5*w <= y-cy <= 2.5*w:
            continue
        prev = start
        near = None
        for current in segment[i+1:]:
            if (current["state"] not in FLIGHT_STATES or not measured(current)
                or current["frame_id"] != prev["frame_id"]+1
                or not 0 < current["timestamp_s"]-prev["timestamp_s"] <= .034
                or current["timestamp_s"]-start["timestamp_s"] > 1.25):
                break
            x1, y1 = prev["ball_u"], prev["ball_v"]
            x2, y2 = current["ball_u"], current["ball_v"]
            direct = y1 < cy <= y2 and left+.12*w <= x1+(x2-x1)*(cy-y1)/(y2-y1) <= right-.12*w
            descent = near is not None and y2-near["ball_v"] >= .18*w
            if direct or descent:
                def ev(row, kind):
                    u,v = row.get("native_ball", (row["ball_u"],row["ball_v"]))
                    return dict(kind=kind,frame_id=row["frame_id"],timestamp_s=row["timestamp_s"],ball_u=u,ball_v=v)
                yield dict(event_type="SHOT_ATTEMPT",status="REVIEW",confidence=.35,
                           timestamp_s=start["timestamp_s"],end_timestamp_s=current["timestamp_s"],
                           start_frame_id=start["frame_id"],end_frame_id=current["frame_id"],
                           player_id=start["controller"],team=start.get("controller_team"),
                           recipient_id=None,outcome="UNKNOWN",points=None,
                           evidence=[ev(start,"close_release"),ev(prev if direct else near,"rim_approach"),ev(current,"observed_descent")])
                break
            if near is None and abs(x2-cx)<=1.5*w and abs(y2-cy)<=.5*w:
                near = current
            prev = current


def augment(rows, geom, anchors, baseline):
    passes = [e for _, seg in groupby(rows,key=lambda r:r["shot"])
              for e in recognize_events(seg) if e["event_type"]=="PASS"]
    existing = list(baseline["shots"])
    added = []
    for segment, rim in rim_segments(rows,geom,anchors):
        for e in close_candidates(segment,rim):
            if not any(overlaps(e,p) for p in existing+passes+added):
                e["event_id"] = f"C{len(added)}"
                added.append(e)
    return dict(baseline, shots=existing+added)


def acquire():
    archive = d.SOURCE/"test_shard_0001.tar.gz"
    index = d.SOURCE/"test.parquet"
    freeze = d.SOURCE/"close_prereg.json"
    d.require(d.sha(archive)==ARCHIVE_SHA and d.sha(index)==INDEX_SHA and d.sha(freeze)==FREEZE_SHA,"Pinned sources")
    chosen = [r for r in pq.read_table(index).to_pylist()
              if r["court"]=="fiba" and r["annotation_shard"].endswith("0001.tar.gz")]
    d.require(tuple(r["clip_id"] for r in chosen)==IDS and len({r["seed"] for r in chosen})==4,"Frozen cohort")
    d.write(OUT/"prereg.json",d.load(freeze))
    members = {}
    found = set()
    with tarfile.open(archive,"r|gz") as tar:
        for m in tar:
            cid = m.name.split("/")[0]
            if cid not in IDS: continue
            k = {cid+"/labels/master.jsonl":"master",cid+"/labels/coco/instances_keypoints.json":"coco"}.get(m.name)
            if k is None: continue
            d.require(m.isfile() and 0<m.size<40_000_000,"Bounded label member")
            with tar.extractfile(m) as f:
                value = [json.loads(line) for line in f] if k=="master" else json.load(f)
            d.require(cid not in found and k not in members.setdefault(cid,{}),"Unique members")
            members[cid][k] = value
            if set(members[cid])=={"master","coco"}:
                block=members.pop(cid)
                obs,truth=d.split_clip(cid,**block,events=[])
                geom,anchors=b.camera_geometry(block["master"])
                d.write(OUT/(cid+".inputs.json"),obs)
                d.write(OUT/(cid+".state.json"),truth["frames"])
                d.write(OUT/(cid+".geometry.json"),dict(rows=geom,anchors=anchors))
                found.add(cid)
    d.require(found==set(IDS),"Selected labels")
    return chosen


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    d.require(not any(OUT.iterdir()),"No overwrite")
    chosen=acquire()
    for cid in IDS:
        obs=d.load(OUT/(cid+".inputs.json"))
        state=d.load(OUT/(cid+".state.json"))
        g=d.load(OUT/(cid+".geometry.json"))
        rows=b.evidence(obs,state,True)
        base=b.candidates(rows,g["rows"],g["anchors"])
        challenge=augment(rows,g["rows"],g["anchors"],base)
        d.write(OUT/(cid+".baseline.json"),base)
        d.write(OUT/(cid+".challenge.json"),challenge)
    per={};total=Counter()
    for r in chosen:
        cid=r["clip_id"]
        truth=b.shot_truth(json.loads(r["events_json"]))
        d.write(OUT/(cid+".truth.json"),truth)
        base=d.load(OUT/(cid+".baseline.json"))
        trial=d.load(OUT/(cid+".challenge.json"))
        n=len(base["shots"])
        d.require(trial["shots"][:n]==base["shots"],"Baseline unchanged")
        d.require(all(e["status"]=="REVIEW" and e["points"] is None for e in trial["shots"]),"No credits")
        p0=align(base["shots"],truth);p1=align(trial["shots"],truth)
        old={t["event_id"] for _,t in p0};new={t["event_id"] for _,t in p1}
        matched_add=sum(p["event_id"].startswith("C") for p,t in p1)
        x=dict(reference=len(truth),baseline=n,baseline_matched=len(p0),challenge=len(trial["shots"]),
               challenge_matched=len(p1),added=len(trial["shots"])-n,added_matched=matched_add,
               extra_unmatched=len(trial["shots"])-n-matched_add,lost_reference=len(old-new),
               new_reference=len(new-old),new_correct_actor=sum(p["player_id"]==t["player_id"] and t["event_id"] not in old for p,t in p1),
               new_kinds=[t["shot_kind"] for p,t in p1 if t["event_id"] not in old])
        total.update({k:v for k,v in x.items() if isinstance(v,int)})
        per[cid]=x
    gate=total["new_reference"]>=1 and total["extra_unmatched"]==0 and total["lost_reference"]==0
    report=dict(pooled=dict(total),per_clip=per,gate_pass=gate)
    d.write(OUT/"report.json",report)
    print(json.dumps(report,sort_keys=True))


if __name__=="__main__":
    main()
