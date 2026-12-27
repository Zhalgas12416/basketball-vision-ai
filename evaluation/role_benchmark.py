"""Local development/validation benchmark for role screening. No test split."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from adapters.active_player import cues, decide
from adapters.continuity import associate_players
from adapters.player_cues import MotionSupport
from configs import config
from evaluation.team_statistics import match
from identification.role_classifier import VARIANTS, role_features, fit_role, score_role
from scripts.team_data import sources, reference, proposals

DEFAULT_THRESHOLD = .5


def reference_splits(root):
    result = defaultdict(list)
    for i in range(2,5):
        for key, rows in reference(root/"annotations"/f"pair{i}.csv").items():
            result[key].extend(r for r in rows if r["truth"] in ("A","B","NONPLAYER") and r["role"] not in ("unknown",))
    return result


def observations(root, cache, split, with_context=False):
    clips = sources(root/f"{split}_frames.csv")
    labels = reference_splits(root)
    records = []
    for clip, anchors in clips.items():
        targets = set(anchors)
        paths = {fid:(t,cache/clip/f"{fid}.png",cal) for fid,(t,_,cal) in anchors.items()}
        if with_context:
            for file in (cache/clip).glob("*.proposals.json"):
                fid = int(file.name.split(".")[0])
                if fid not in targets:
                    obj=json.loads(file.read_text())
                    if "context" in obj:
                        paths[fid] = obj["time"],cache/clip/f"{fid}.png",False
        motion = MotionSupport()
        stream = associate_players(proposals(clip, paths), appearance=True,
                                   person_score=config.PERSON_MIN_SCORE,kit_min_score=config.PERSON_MIN_SCORE)
        for frame, people in stream:
            fid, t = frame.frame_id,frame.timestamp_s
            image = frame.image
            start = perf_counter()
            signals = cues(image,image.size,people,t,motion)
            if fid not in targets:
                continue
            rgb = np.asarray(image)
            candidates=[]
            for person,signal in zip(people,signals):
                prob,active,reason = decide(signal)
                features = role_features(rgb,person.bbox_xyxy,signal)
                candidates.append(dict(box=person.bbox_xyxy,features=features.tolist(),
                                       active=active,score=prob,temp_track_id=person.temp_track_id))
            elapsed = perf_counter()-start
            for truth, pred, iou in match(labels[clip,fid],candidates):
                if pred is None or truth is None:
                    continue
                records.append(dict(**pred,clip_id=clip,frame_id=fid,timestamp_s=t,
                                    calibration=anchors[fid][2],role=truth["role"],truth=truth["truth"],
                                    iou=iou,ms=elapsed*1000/max(1,len(candidates))))
        print("Role observations",split,clip,flush=True)
    return records


def matrix(rows):
    X = np.array([r["features"] for r in rows])
    y = np.array([r["truth"] in ("A","B") for r in rows],dtype=int)
    return X,y


def metrics(rows,scores,threshold):
    _,y = matrix(rows)
    scores = np.asarray(scores,float)
    pred = scores>=threshold
    tn,tp,fn,fp = [int(a.sum()) for a in ((~pred)&(y==0),pred&(y==1),(~pred)&(y==1),pred&(y==0))]
    ref=np.array([r["role"]=="referee" for r in rows])
    return dict(n=len(y),players=tp+fn,nonplayers=tn+fp,tp=tp,tn=tn,fp=fp,fn=fn,
                player_recall=tp/max(1,tp+fn),nonplayer_rejection=tn/max(1,tn+fp),
                referee_rejection=int((ref&~pred).sum())/max(1,int(ref.sum())),
                referee_count=int(ref.sum()),threshold=float(threshold),
                assigned=Counter(r["role"] for r,p in zip(rows,pred) if p),
                brier=float(np.mean((scores-y)**2)))


def group_scores(rows,method,reg):
    """Out-of-game scores, each model trained on all other development games."""
    X,y=matrix(rows)
    groups=np.array([r["clip_id"] for r in rows])
    scores=np.zeros(len(y))
    for game in sorted(set(groups)):
        valid=groups==game
        model=fit_role(X[~valid],y[~valid],method,reg)
        scores[valid]=score_role(model,X[valid])
    return scores


def threshold_for(rows,scores,min_recall):
    """Maximize rejection subject to a player recall constraint on development only."""
    candidates=np.r_[0.,np.arange(.05,1.,.025)]
    options=[metrics(rows,scores,v) for v in candidates]
    feasible=[m for m in options if m["player_recall"]>=min_recall]
    return max(feasible,key=lambda s:(s["nonplayer_rejection"],s["player_recall"])),options


def benchmark(root,cache,out,context=False):
    out.mkdir(parents=True,exist_ok=False)
    train=observations(root,cache,"train",context)
    baseline=metrics(train,[float(r["active"]) for r in train],.5)
    min_recall=max(.95,baseline["player_recall"]-.02)
    variants=[]
    X,y=matrix(train)
    for variant in VARIANTS:
        for reg in (.03,.1,.3):
            scores=group_scores(train,variant,reg)
            best,curve=threshold_for(train,scores,min_recall)
            model=fit_role(X,y,variant,reg)
            variants.append(dict(variant=variant,reg=reg,model=model,development=best,
                                 curve=curve,score50=metrics(train,scores,.5),
                                 per_game={g:metrics([r for r in train if r["clip_id"]==g],
                                        [float(p) for r,p in zip(train,scores) if r["clip_id"]==g],
                                        best["threshold"]) for g in sorted(set(r["clip_id"] for r in train))}))
    winner=max(variants,key=lambda v:(v["development"]["nonplayer_rejection"],v["development"]["player_recall"]))
    report=dict(protocol=dict(context=context,training="leave one game out development scores",
                               selection="maximize nonplayer rejection subject to minimum player recall",
                               minimum_recall=min_recall,validation="frozen thresholds; later target frames only",
                               test_used=False,unmatched="not scored",labels="AI-assisted partial visual references"),
                baseline=baseline,variants=variants,selected=dict(variant=winner["variant"],
                             reg=winner["reg"],threshold=winner["development"]["threshold"]))
    # Freeze the policy before opening the validation manifest.
    model=dict(winner["model"],threshold=winner["development"]["threshold"])
    (out/"model.json").write_text(json.dumps(model,indent=2))
    (out/"development.json").write_text(json.dumps(report,indent=2))
    validation=[r for r in observations(root,cache,"validation",context) if not r["calibration"]]
    X,_=matrix(validation)
    report["baseline_validation"]=metrics(validation,[float(r["active"]) for r in validation],.5)
    for candidate in variants:
        scores=score_role(candidate["model"],X)
        candidate["validation"]=metrics(validation,scores,candidate["development"]["threshold"])
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    print("Baseline",baseline,flush=True)
    print("Chosen",report["selected"],winner["development"],flush=True)
    print("Validation baseline",report["baseline_validation"],flush=True)
    print("Validation frozen",winner["validation"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--context",action="store_true")
    p.add_argument("--root",type=Path,default=Path("data/games_01"))
    p.add_argument("--cache",type=Path,default=Path("runs/team_cache_01"))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    cv2.setNumThreads(4)
    benchmark(a.root,a.cache,a.out,a.context)
