"""Evaluate a frozen classifier on independent native references and cached detections."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from adapters.player_recovery import iou
from evaluation.team_cache import METHODS, prepare, digest
from evaluation.team_context import extend
from evaluation.team_statistics import agreement, grouped, match, metrics, reason, ratio
from identification.team_metrics import TEAMS
from scripts.team_data import load_rows, reference
from scripts.team_run import dump, export, peak_mib, sweep
from visualization.team_generalization_debug import render


def read_labels(paths, clips, splits):
    grouped_refs = defaultdict(list)
    for path in paths:
        for key, labels in reference(path).items():
            clip,fid = key
            t,_,cal = clips[clip][fid]
            for r in labels:
                x,y,u,v = r["box"]
                if not (0<=x<u<=1920 and 0<=y<v<=1080) or r["truth"] not in (*TEAMS,"NONPLAYER","UNKNOWN"):
                    raise ValueError((path,key,r))
                if any(r["box"]==prev["box"] for prev in grouped_refs[key]):
                    raise ValueError(("duplicate reference",key))
                r.update(frame_id=fid,split=splits[clip],timestamp_s=t,calibration=cal,
                         subject=r.get("subject") or None,x1=x,y1=y,x2=u,y2=v)
                grouped_refs[key].append(r)
    return grouped_refs


def parquet(path,rows):
    pq.write_table(pa.table({k:[r.get(k) for r in rows] for k in dict.fromkeys(
        k for r in rows for k in r)}),path)


def by_image(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["clip_id"],r["frame_id"]].append(r)
    return groups


def combine(refs, predictions, oracle, threshold, raw):
    for key, labels in refs.items():
        clip,fid = key
        targets = [r for r in labels if r["truth"] in TEAMS]
        answers = oracle.get(key,[])
        if [r["box"] for r in targets] != [tuple(p["box"]) for p in answers]:
            raise ValueError(("oracle mismatch",key))
        known = {id(r):p["team"] for r,p in zip(targets,answers)}
        for actual,pred,q in match(labels,predictions.get(key,[]),threshold):
            r,p = actual or {}, pred or {}
            truth,team = r.get("truth"),p.get("team","MISSING")
            failure = reason(truth,team,p.get("reason"))
            if failure=="no_matched_track":
                failure = ("proposal_without_match" if any(iou(r["box"],b[:4])>=threshold
                           for b in raw[key]) else "no_overlapping_proposal")
            row = {k:p.get(k) for k in ("temp_track_id","box","region","confidence","p_a",
                   "reason","prototypes","active_score","active_reason","margin","version","evidence")}
            row.update({k:r.get(k) or None for k in ("visibility","orientation","lighting",
                                                     "blur","role","subject","uncertainty")})
            yield dict(row,clip_id=clip,frame_id=fid,split=labels[0]["split"],
                       timestamp_s=labels[0]["timestamp_s"],calibration=labels[0]["calibration"],
                       active=bool(p["active"]) if pred else None,truth=truth,team=team,
                       failure=failure,iou=q,reference_box=r.get("box"),oracle_team=known.get(id(r)))


def summarize(rows):
    m = metrics(rows)
    oracle = [dict(r,team=r["oracle_team"],p_a=None,temp_track_id=None)
              for r in rows if r["truth"] in TEAMS]
    n = len(oracle)
    correct = sum(r["team"]==r["truth"] for r in oracle)
    assigned = sum(r["team"] in TEAMS for r in oracle)
    m.update(oracle_correct=correct,oracle_accuracy=ratio(correct,n),
             oracle_precision=ratio(correct,assigned),oracle_coverage=ratio(assigned,n),
             oracle_aligned=ratio(sum(max(sum(r["truth"]==r["team"] for r in g),
                                           sum(r["truth"]!=r["team"] and r["team"] in TEAMS for r in g))
                                        for g in grouped(oracle,"clip_id").values()),n))
    return m


def summary_row(name, group, stats):
    return dict(method=name,group=group,**{k:v for k,v in stats.items()
                                        if v is None or isinstance(v,(int,float))})


def stability(rows):
    games = grouped(rows,"clip_id")
    summary = {}
    for clip,g in games.items():
        source = next((r for r in g if r["prototypes"] is not None),None)
        summary[clip] = dict(initialized=source is not None)
        if source:
            a,b = np.array(source["prototypes"])
            summary[clip].update(separation=float(np.linalg.norm(a-b)),
                                  distinct_versions=len({r["version"] for r in g if r["version"]}))
    return summary


def diagnose(rows,clips,raw):
    """Audit the fixed mask and detector stages without changing their outputs."""
    from PIL import Image
    from identification.uniform_features import extract
    totals = Counter()
    by_game = {}
    by_role = defaultdict(Counter)
    for clip,game in grouped(rows,"clip_id").items():
        counts = Counter()
        for fid,frame in grouped(game,"frame_id").items():
            key = clip,fid
            t,path,cal = clips[clip][fid]
            if cal:
                for r in frame:
                    if r["active"] and r["evidence"] is not None:
                        counts["calibration_with_score"] += 1
                        counts["calibration_known_other"] += int(r["truth"]=="NONPLAYER")
                continue
            with Image.open(path) as im:
                rgb = np.asarray(im.convert("RGB"))
            refs = [{"box":r["reference_box"],"truth":r["truth"]} for r in frame
                    if r["reference_box"] is not None]
            for ref,p,_ in match(refs,[{"box":b[:4]} for b in raw[key]]):
                if p:
                    counts["proposals"] += 1
                    if ref:
                        counts["proposal_player" if ref["truth"] in TEAMS else "proposal_other"] += 1
            for r in frame:
                if r["truth"]=="NONPLAYER":
                    role = by_role[r["role"]]
                    role["references"] += 1
                    role["matched"] += int(r["box"] is not None)
                    role["assigned"] += int(r["team"] in TEAMS)
                if r["truth"] not in TEAMS:
                    continue
                counts["players"] += 1
                if r["failure"]=="invalid_region":
                    # Same geometric bounds, no skin-colour exclusion.
                    valid = extract(rgb,r["box"],region="fixed",space="hsv") is not None
                    counts["mask_only_invalid" if valid else "geometry_invalid"] += 1
        by_game[clip] = dict(counts)
        totals.update(counts)
    return dict(by_game=by_game,counts=dict(totals),nonplayers=by_role,
                proposal_recall=ratio(totals["proposal_player"],totals["players"]),
                proposal_yield=ratio(totals["proposal_player"],totals["proposals"]))


def prototype_audit(observations,policy,refs):
    """Prefix initialization, feature spread and known fit contamination."""
    from identification.team_prototypes import discover
    spec = policy["region"],policy["space"]
    output = {}
    for clip,group in grouped([r for r in observations if r["calibration"]],"clip_id").items():
        rows = [r for r in group if r["active"] and r["vectors"][spec] is not None]
        matched = Counter()
        for fid,frame in grouped(rows,"frame_id").items():
            for ref,p,_ in match(refs[clip,fid],frame):
                if p:
                    matched[ref["truth"] if ref else "unmatched"] += 1
        times = sorted({r["timestamp_s"] for r in group})
        info = dict(fit_observations=matched,first_fit_s=None,first_fit_samples=None)
        for time in times:
            prefix = [r for r in rows if r["timestamp_s"]<=time]
            centers,samples = discover(prefix,spec,policy["method"],policy["aggregation"])
            if centers is None:
                continue
            if info["first_fit_s"] is None:
                info.update(first_fit_s=time,first_fit_samples=len(samples))
            d = np.linalg.norm(samples[:,None]-centers,axis=2)
            info.update(centers=centers.tolist(),counts=np.bincount(d.argmin(1)).tolist(),
                        mean_squared_residual=float(np.mean(d.min(1)**2)))
        output[clip] = info
    return output


def evaluate_run(clips,refs,policies,out,*,context=False):
    start = perf_counter()
    specs = sorted({(p["region"],p["space"]) for p in policies.values() if p})
    observations,costs = load_rows(clips,specs)
    preparation = perf_counter()-start
    raw = {k:json.loads(clips[k[0]][k[1]][1].with_suffix(".proposals.json").read_text())["tiles"]
           for k in refs}
    # Each manual crop gets its own local identifier. Subject labels never enter inference.
    manual = defaultdict(list,{k:[dict(r,subject=None) for r in g] for k,g in refs.items()})
    inputs,_ = load_rows(clips,specs,oracle=manual)
    all_rows,per_game,comparison = [],[],[]
    report = dict(preparation_s=preparation,observations=len(observations),methods={},
                  is_context=context,scored_frames=sum(not group[0]["calibration"] for group in refs.values()),
                  target_frames=len(refs),input_frames=sum(len(f) for f in clips.values()))
    for name,policy in policies.items():
        timings = []
        for _ in range(2):
            tic = perf_counter()
            results = list(sweep(observations,policy))
            timings.append(perf_counter()-tic)
            signature = [(r["team"],r["p_a"],r["temp_track_id"]) for r in results]
            if len(timings)==1:
                first = signature
            elif first != signature:
                raise ValueError("Unstable replay")
        oracle = by_image(sweep(inputs,dict(policy,gate=False) if policy else None))
        predictions = by_image(results)
        matched = list(combine(refs,predictions,oracle,.5,raw))
        evaluation = [r for r in matched if not r["calibration"]]
        for r in matched:
            r["method"] = name
        all_rows.extend(matched)
        spec = (policy["region"],policy["space"]) if policy else "baseline"
        seconds = costs[spec]+mean(timings)
        detail = dict(repeat_match=True,sweep_s=timings,descriptor_s=costs[spec],
                      rows_per_s=len(observations)/seconds,ms_per_row=seconds*1000/len(observations),
                      discovery=stability(matched),groups={})
        games = {k:summarize(v) for k,v in grouped(evaluation,"clip_id").items()}
        for key,stats in games.items():
            per_game.append(summary_row(name,key,stats))
        for key,group in [("all",evaluation),*grouped(evaluation,"split").items()]:
            stats = summarize(group)
            for field in ("accuracy","end_to_end","aligned_accuracy","coverage"):
                values = [games[c][field] for c in grouped(group,"clip_id") if games[c][field] is not None]
                stats["macro_"+field] = mean(values) if values else None
            detail["groups"][key] = stats
            comparison.append(summary_row(name,key,stats))
        if policy:
            detail["initialization"] = prototype_audit(observations,policy,refs)
        detail["target_track_lengths"] = dict(Counter(len(g) for g in
            grouped([dict(r,key=(r["clip_id"],r["temp_track_id"])) for r in evaluation
                     if r["truth"] in TEAMS and r["box"] is not None],"key").values()))
        report["methods"][name] = detail
        if name==METHODS[0]:
            report["diagnosis"] = diagnose(matched,clips,raw)
            report["iou_sensitivity"] = {str(v):summary_row(name,"all",summarize(
                [r for r in combine(refs,predictions,oracle,v,raw) if not r["calibration"]]))
                for v in (.3,.5,.7)}
            report["without_high_uncertainty"] = summarize(
                [r for r in evaluation if r["uncertainty"]!="high"])
            report["strata"] = {k:{str(label):summary_row(name,str(label),summarize(g))
                for label,g in grouped([r for r in evaluation if r["truth"] in TEAMS],k).items()}
                for k in ("lighting","visibility","orientation","blur","uncertainty")}
            if not context:
                render(out,evaluation,{k:clips[k[0]][k[1]][1] for k in refs})
        print(name,detail["groups"]["all"]["correct"],flush=True)
    export(out/"team_per_game_metrics.csv",per_game)
    export(out/"team_generalization_comparison.csv",comparison)
    export(out/"team_failure_analysis.csv",[r for r in all_rows if not r["calibration"]
           and r["failure"] not in ("correct","nonplayer_unassigned","unmatched_prediction")])
    parquet(out/"team_predictions.parquet",all_rows)
    report.update(peak_process_mib=peak_mib(),gpu_used=False,elapsed_s=perf_counter()-start)
    dump(out/"team_generalization_metrics.json",report)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--data",type=Path,default=Path("data/games_01"))
    cli.add_argument("--cache",type=Path,default=Path("runs/team_cache_01"))
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--context",action="store_true")
    args = cli.parse_args()
    root,out = args.data,args.out
    clips,splits,freeze,audit = prepare(root,args.cache)
    paths = [root/"annotations"/f"pair{i}.csv" for i in range(1,5)]
    refs = read_labels(paths,clips,splits)
    if set(refs)!={(c,f) for c,g in clips.items() for f in g}:
        raise ValueError("Review every original frame before scoring")
    second = read_labels([root/"annotations"/"audit.csv"],clips,splits)
    if len(second)!=16:
        raise ValueError("Incomplete second pass")
    out.mkdir(parents=True,exist_ok=False)
    labels = [r for g in refs.values() for r in g]
    export(out/"ground_truth_players.csv",labels)
    parquet(out/"ground_truth_players.parquet",labels)
    dump(out/"annotation_audit.json",dict(agreement=agreement(refs,second),
         reference_sha256=digest(out/"ground_truth_players.csv"),review="AI visual, no human verification",
         roles=dict(Counter(r["role"] for r in labels)),truth=dict(Counter(r["truth"] for r in labels))))
    dump(out/"dataset_audit.json",audit)
    dump(out/"frozen_experiment_config.json",freeze)
    evaluate_run(clips,refs,freeze["policy"],out)
    if args.context:
        extend(clips,audit,root,args.cache)
        if any(len(g)!=48 for g in clips.values()):
            raise ValueError("Expected three preceding frames per target")
        (out/"context").mkdir()
        evaluate_run(clips,refs,freeze["policy"],out/"context",context=True)


if __name__=="__main__":
    main()
