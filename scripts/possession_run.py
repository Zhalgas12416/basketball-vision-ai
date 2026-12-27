"""Evaluate cached native-pixel associations without modifying upstream tracks."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq

from configs import possession as c
from events.ball_player_association import features, ranked, visual
from scripts.timeline_run import controls, calibration, join, peak_memory, records, write_csv


def load(args):
    model = calibration(args.players)
    seq, _, teams = join(args.players, args.ball, model, args.roles)
    frames = []
    def table(name):
        return pq.read_table(args.run/(name+".parquet")).to_pylist()
    players = {(r["frame_id"], r["player_id"]): r for r in table("players")}
    for (people, raw), base, ball in zip(seq, table("timeline"), table("ball_trajectory"), strict=True):
        for row in (base, ball):
            if (row["clip_id"] != raw.clip_id or row["frame_id"] != raw.frame_id
                    or abs(row["timestamp_s"]-raw.timestamp_s) > 1e-6):
                raise ValueError("Unaligned cache")
        if raw.bbox_xyxy:
            x, y, r, b = raw.bbox_xyxy
            if ((x+r)/2, (y+b)/2) != (ball["raw_u"], ball["raw_v"]):
                raise ValueError("Wrong ball source")
        elif ball["raw_u"] is not None:
            raise ValueError("Wrong ball source")
        group = []
        for p in people:
            pid = p.temp_track_id
            ref = p.label == "referee"
            item = {} if ref else players.pop((raw.frame_id, pid))
            if not ref and list(p.bbox_xyxy) != [item[k] for k in ("x1","y1","x2","y2")]:
                raise ValueError("Wrong player source")
            group.append(dict(id=pid, temp=item.get("temp_track_id", pid), official=ref,
                              team=item.get("team"), box=list(p.bbox_xyxy)))
        frames.append(dict(**ball, base=base, people=group, size=model["reference"]["image_size"]))
    if players:
        raise ValueError("Unused player observations")
    start = perf_counter()
    replay = list(controls(seq,frames,teams))
    baseline_s = perf_counter()-start
    if any(any(row[k] != f["base"][k] for k in ("controller","state"))
           for row,f in zip(replay,frames,strict=True)):
        raise ValueError("Fresh FSM differs from cached baseline")
    return frames, baseline_s


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "players", "ball", "roles", "labels", "video", "out"):
        parser.add_argument("--"+key, type=Path, required=key not in ("roles", "video"))
    parser.add_argument("--split", type=int, required=True)
    parser.add_argument("--policy", default="time", choices=("baseline",)+c.POLICIES)
    parser.add_argument("--feature", default="chest", choices=c.FEATURES)
    return parser.parse_args()


def export(frames, output, labels, args):
    from scripts.possession_evaluation import match
    rows, groups, failures = [], [], []
    last = state_start = previous = None
    links = {}
    for f, decision in zip(frames, output, strict=True):
        fid, t = f["frame_id"], f["timestamp_s"]
        label = labels.get(fid, {})
        truth = label.get("state", "UNKNOWN")
        ref = match(f,label)
        if ref:
            links[ref] = label["subject"]
        if truth != "CONTROL":
            links.clear()
        owner = decision["controller"]
        if f["accepted"]:
            last = t
        pair = decision["state"], owner
        if pair != previous:
            state_start = t
        group = [dict(**p, cost=cost, rank=j+1, frame_id=fid, timestamp_s=t,
                      clip_id=f["clip_id"], provenance=f["provenance"])
                 for j,(cost,pid,p) in enumerate(ranked(f,args.feature))]
        groups.append(group)
        verdict = "unscored"
        if truth != "UNKNOWN":
            if owner:
                correct = truth=="CONTROL" and (owner==ref or
                          (not ref and pair[0]=="CONTROL_GRACE" and links.get(owner)==label["subject"]))
                verdict = ("retained" if pair[0]=="CONTROL_GRACE" else "matched") if correct else "wrong"
            else:
                verdict = "miss" if truth=="CONTROL" else "no assignment"
        row = {k:v for k,v in f.items() if k not in ("people","features","size","patch","flow","base")}
        row.update(decision, reference=truth, subject=label.get("subject"), verdict=verdict,
                   reference_team=label.get("team"), visibility=label.get("visibility"),
                   annotation_uncertainty=label.get("uncertainty"), scene=label.get("scene"),
                   baseline_state=f["base"]["state"], baseline_owner=f["base"]["controller"],
                   previous_state=previous[0] if previous else None,
                   controller_team=next((p["team"] for p in f["people"] if p["id"]==owner),
                                        rows[-1]["controller_team"] if owner and rows and rows[-1]["controller"]==owner else None),
                   state_s=t-state_start, gap_s=round(t-last,3) if last is not None else None,
                   candidate_ids=[p["id"] for p in group], candidate_costs=[p["cost"] for p in group],
                   flow_distance=f.get("flow",{}).get(owner), patch_score=f.get("patch",{}).get(owner))
        rows.append(row)
        previous = pair
        if truth=="CONTROL" and row["baseline_state"]!="PLAYER_CONTROL":
            failures.append(dict(frame_id=fid, timestamp_s=t, state=row["baseline_state"],
                                 provenance=f["provenance"], missing_owner_box=not ref,
                                 occlusion=label["visibility"], scene=label["scene"],
                                 error_px=((f["u"]-float(label["u"]))**2+(f["v"]-float(label["v"]))**2)**.5
                                 if f["u"] is not None and label["u"] else None,
                                 candidate=group[0]["id"] if group else None,
                                 ambiguous=len(group)>1 and group[1]["cost"]-group[0]["cost"]<c.MARGIN,
                                 verdict=verdict))
    def parquet(name, data):
        if not data:
            raise ValueError("No data for "+name)
        keys = list(dict.fromkeys(k for row in data for k in row))
        pq.write_table(pa.table({k:[r.get(k) for r in data] for k in keys}),args.out/(name+".parquet"))
    parquet("possession_timeline",rows)
    parquet("association_candidates",[p for g in groups for p in g])
    write_csv(args.out/"possession_timeline.csv",rows)
    if failures:
        write_csv(args.out/"failure_audit.csv",failures)
    return rows, groups


def main(args):
    import cv2
    from events.possession_temporal import infer
    from scripts.possession_evaluation import compare, score
    from visualization.possession_debug import plots, render
    cv2.setNumThreads(1)
    start = perf_counter()
    frames, baseline_s = load(args)
    labels = {}
    first = frames[0]["frame_id"]
    split = args.split-first
    if not 0 < split < len(frames):
        raise ValueError("Invalid split")
    for r in records(args.labels):
        i = int(r["frame_id"])
        if r["clip_id"] != frames[0]["clip_id"] or not first <= i < first+len(frames) or i in labels:
            raise ValueError("Unpaired reference")
        labels[i] = r
    if not args.video and (args.feature in ("wrist","boundary") or args.policy in ("patch","flow")):
        raise ValueError("Video required for visual evidence")
    args.out.mkdir(parents=True, exist_ok=False)
    masks, costs = visual(args.video,frames,args.split) if args.video else ({},{})
    costs["baseline_s"] = baseline_s
    features(frames,masks)
    output = infer(frames,args.feature,args.policy)
    rows, groups = export(frames,output,labels,args)
    elapsed = perf_counter()-start
    # Reset motion history and evidence at the split for evaluation.
    test = features(frames[split:],masks)
    benchmark = compare(frames,labels,split,costs)
    if not args.video:
        benchmark = [r for r in benchmark if r["policy"] not in ("patch","flow") and r["feature"] not in ("boundary","wrist")]
    metrics = score(test,infer(test,args.feature,args.policy),labels)
    write_csv(args.out/"possession_comparison.csv",
              [{k:v for k,v in r.items() if k not in ("intervals","confusion","reliability")} for r in benchmark])
    plots(args.out,rows,groups,metrics)
    tick = perf_counter()
    if args.video:
        render(args.video,args.out,frames,rows,groups)
    report = dict(policy=args.policy, feature=args.feature, split=args.split, frames=len(rows),
                  selected=metrics, costs=costs, visual_masks=len(masks), export_s=elapsed,
                  export_fps=len(rows)/elapsed, render_s=perf_counter()-tick,
                  peak_rss_mib=peak_memory(),device="CPU",cuda_mib=0, comparisons=benchmark)
    (args.out/"possession_metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(args.out,metrics["exact"],metrics["wrong"],report["export_s"])


if __name__=="__main__":
    main(arguments())
