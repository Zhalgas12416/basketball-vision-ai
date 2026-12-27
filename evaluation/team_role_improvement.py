"""Train-only policy ablations and frozen validation for team and role improvements."""
import argparse
from collections import defaultdict, Counter
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import csv
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from evaluation.team_cache import BASE, SHA256, digest
from evaluation.team_statistics import grouped, match, metrics, reason
from identification.foreground_features import VARIANTS, extract
from identification.role_classifier import features_for_rows, fit_role, score_role
from identification.robust_team_prototypes import METHODS
from identification.team_policy import predict_rows as predictions
from scripts.team_data import sources, reference, load_rows
from scripts.team_run import dump, peak_mib
from visualization.team_generalization_debug import render

SPEC = ("adaptive","hsv")


def frozen_inputs(root, cache, split, specs):
    # Only the requested split and its native PNGs are opened.
    clips = sources(root/f"{split}_frames.csv")
    refs = defaultdict(list)
    for i in ((1,) if split == "test" else range(2, 5)):
        for (c,f),rs in reference(root/"annotations"/f"pair{i}.csv").items():
            if c in clips:
                refs[c,f].extend(rs)
    for c,frames in clips.items():
        for f,(t,src,flag) in frames.items():
            p = cache/c/f"{f}.png"
            obj = json.loads(p.with_suffix(".proposals.json").read_text())
            if obj["identity"] != [BASE,digest(src),SHA256] or digest(p)!=obj["identity"][1]:
                raise ValueError("Cached detector input mismatch")
            frames[f] = t,p,flag
    rows, cost = load_rows(clips, specs)
    return clips, refs, rows, cost


def inputs(root,cache,split):
    clips, refs, rows, cost = frozen_inputs(root, cache, split, [SPEC, ("skin", "hsv")])
    start = perf_counter()
    features = features_for_rows(rows,clips)
    role_seconds = perf_counter()-start
    labels = np.full(len(rows),-1)
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        groups[r["clip_id"],r["frame_id"]].append(i)
    for key,ids in groups.items():
        pred = [dict(rows[i],index=i) for i in ids]
        for a,b,_ in match(refs[key],pred):
            if a and b and a["truth"] in ("A","B","NONPLAYER"):
                labels[b["index"]] = int(a["truth"] in ("A","B"))
    # Same observations for every ablation, compute independent descriptors once.
    timings = defaultdict(float, adaptive=cost[SPEC], skin=cost["skin","hsv"], role_features=role_seconds)
    for key,ids in groups.items():
        with Image.open(clips[key[0]][key[1]][1]) as im:
            rgb = np.asarray(im.convert("RGB"))
        for i in ids:
            r = rows[i]
            for v in VARIANTS:
                start = perf_counter()
                r["vectors"][v,"hsv"] = extract(rgb,r["box"],variant=v)
                timings[v] += perf_counter()-start
    return clips,refs,rows,features,labels,timings


def cross_role(rows,X,y,variant,reg):
    groups = np.array([r["clip_id"] for r in rows])
    scores = np.zeros(len(rows))
    for c in sorted(set(groups)):
        train = (groups!=c)&(y>=0)
        model = fit_role(X[train],y[train],variant,reg)
        scores[groups==c] = score_role(model,X[groups==c])
    model = fit_role(X[y>=0],y[y>=0],variant,reg)
    return scores,model


def scoring(pred,refs,clips,split):
    keys=defaultdict(list)
    for r in pred:
        keys[r["clip_id"],r["frame_id"]].append(r)
    rows=[]
    for key,truth in refs.items():
        t,_,cal = clips[key[0]][key[1]]
        if cal:
            continue
        for a,b,q in match(truth,keys[key]):
            a,b = a or {}, b or {}
            label,team = a.get("truth"),b.get("team","MISSING")
            r={k:b.get(k) for k in ("box","temp_track_id","active","confidence","p_a","region","prototypes","evidence","active_reason")}
            r.update({k:a.get(k) for k in ("role","visibility","orientation","blur","uncertainty","subject")})
            r.update(clip_id=key[0],frame_id=key[1],timestamp_s=t,split=split,
                     truth=label,team=team,iou=q,reference_box=a.get("box"),
                     failure=reason(label,team,b.get("reason")),oracle_team=None)
            rows.append(r)
    s=metrics(rows)
    s["referee_assigned"]=sum(r["role"]=="referee" and r["team"] in ("A","B") for r in rows)
    s["referee_matched"]=sum(r["role"]=="referee" and r["box"] is not None for r in rows)
    s["eligible_ocr_proxy"]=sum(r["team"] in ("A","B") and r["box"] is not None for r in rows)
    fit=Counter()
    for key,truth in refs.items():
        if not clips[key[0]][key[1]][2]:
            continue
        eligible=[r for r in keys[key] if r["active"] and r["feature"] is not None]
        for a,b,_ in match(truth,eligible):
            if b is not None:
                fit[a["truth"] if a else "unmatched"]+=1
    s["fit_input_roles"]=dict(fit)
    return rows,s


def options():
    for feature in ("adaptive","skin",*VARIANTS):
        for method in ("gmm",*METHODS):
            for gate in ("legacy","role"):
                yield dict(feature=feature,method=method,gate=gate,role_threshold=.25)


def run(root,cache,out):
    cv2.setNumThreads(4)
    out.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    clips,refs,rows,X,y,feature_times=inputs(root,cache,"train")
    # Selected via independent role-only development benchmark, not validation.
    role_scores,model=cross_role(rows,X,y,"combined",.03)
    results=[]
    for p in options():
        tic=perf_counter()
        pred=predictions(rows,p,role_scores)
        elapsed=perf_counter()-tic
        matched,s=scoring(pred,refs,clips,"train")
        descriptor=feature_times[p["feature"]]
        if p["gate"]=="role":
            descriptor+=feature_times["role_features"]
        results.append(dict(policy=p,metrics=s,sweep_s=elapsed,
                            estimate_ms_per_row=1000*(elapsed+descriptor)/len(rows)))
    # Prefer aligned accuracy since arbitrary kit naming differs; contamination is
    # a competing objective. Retain policies with no poorer aligned accuracy and
    # fewer nonplayer assignments than the adaptive comparator, if feasible.
    base=next(a for a in results if a["policy"]["feature"]=="adaptive" and a["policy"]["method"]=="gmm" and a["policy"]["gate"]=="legacy")
    def key(a):
        s=a["metrics"]
        return s["aligned_correct"],-s["other_assigned"],s["correct"]
    feasible=[a for a in results if a["metrics"]["other_assigned"]<=base["metrics"]["other_assigned"] and a["metrics"]["aligned_correct"]>=base["metrics"]["aligned_correct"]]
    selected=max(feasible,key=key)
    # Freeze a candidate on development prior to reading validation.
    model["threshold"]=.25
    dump(out/"policy.json",dict(policy=selected["policy"],role_model=model,
                              criterion="maximize aligned correct with no more known nonplayer assignments than baseline"))
    dump(out/"development.json",dict(results=results,feature_seconds=feature_times,
                                    elapsed_s=perf_counter()-start,peak_mib=peak_mib()))
    table=[dict(**r["policy"],correct=r["metrics"]["correct"],
                aligned_correct=r["metrics"]["aligned_correct"],assigned=r["metrics"]["assigned"],
                other_assigned=r["metrics"]["other_assigned"],precision=r["metrics"]["precision"],
                coverage=r["metrics"]["coverage"],estimated_ms_per_row=r["estimate_ms_per_row"])
           for r in results]
    for r in table:
        r["pareto"]=not any((q["aligned_correct"]>=r["aligned_correct"] and
                             q["assigned"]>=r["assigned"] and q["other_assigned"]<=r["other_assigned"] and
                             q["estimated_ms_per_row"]<=r["estimated_ms_per_row"] and
                             any(q[k]!=r[k] for k in ("aligned_correct","assigned","other_assigned","estimated_ms_per_row")))
                             for q in table)
    with (out/"development_comparison.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,table[0]);writer.writeheader();writer.writerows(table)
    clips,refs,rows,X,y,cost=inputs(root,cache,"validation")
    scores=score_role(model,X)
    reports=[]
    for name,p in [("adaptive",base["policy"]),("selected",selected["policy"]),
                   ("skin",dict(base["policy"],feature="skin"))]:
        matched,s=scoring(predictions(rows,p,scores),refs,clips,"validation")
        reports.append(dict(name=name,policy=p,metrics=s))
        for r in matched:
            r["method"]=name
        if name=="selected":
            pq.write_table(pa.Table.from_pylist(matched),out/"validation_timeline.parquet")
            render(out,matched,{(c,f):path for c,g in clips.items() for f,(_,path,_) in g.items()})
    dump(out/"validation.json",dict(results=reports,feature_seconds=cost,
                                  elapsed_s=perf_counter()-start,peak_mib=peak_mib()))
    print("Selected",selected["policy"],flush=True)
    for a in reports:
        s=a["metrics"]
        print(a["name"],s["correct"],s["aligned_correct"],s["assigned"],s["matched"],s["other_assigned"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/games_01"))
    p.add_argument("--cache",type=Path,default=Path("runs/team_cache_01"))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.data,a.cache,a.out)
