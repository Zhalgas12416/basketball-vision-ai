"""C2BG: fixed relative-motion veto for wrist proximity; oracle diagnostic only."""
from collections import Counter,defaultdict
from itertools import groupby
import json
from math import hypot
from pathlib import Path
from unittest.mock import patch

from adapters.base_tracker import Observation
from evaluation import c2bd as d, c2bf as f
from events import possession as fsm

DATA=Path("../c2bf/runs/c2bf")
OUT=Path("runs/c2bg")
PRIOR_SHA="3e248b7b80c3641d26ac9882a101d76b421dfd6153467d954a7293f74d77d3db"
LIMIT=.16
FREEZE=dict(cohort=f.IDS,prior=PRIOR_SHA,arms=["chest","wrist","wrist_motion"],
            veto="Adjacent, same shot, measured ball and same visible player. Compare ball offsets from box center in player heights; veto > .16 heights/frame; unknown motion leaves existing decision.",
            gate="versus chest: supported recall gain >=10pp, precision loss <=1pp, false control increase <=2pp; versus wrist: strict false control reduction and supported recall loss <=3pp",
            scope="Four distinct external synthetic test seeds previously used in C2BF oracle shot diagnostic, not untouched formal holdout. No detector/model/production changes.")


def relative(row, pid):
    if row is None or not row.get("ball"):return None
    player=next((p for p in row["people"] if p["id"]==pid and p["role"]=="player"),None)
    if player is None:return None
    x,y,r,b=player["box"]; h=b-y
    l,t,u,v=row["ball"]
    return ((l+u-x-r)/(2*h),(t+v-y-b)/(2*h))


def speed(previous, current, pid):
    if previous is None or current["frame"]!=previous["frame"]+1 or current["shot"]!=previous["shot"] or not 0<current["time"]-previous["time"]<=.034:
        return None
    a, b = relative(previous,pid),relative(current,pid)
    return hypot(a[0]-b[0],a[1]-b[1]) if a is not None and b is not None else None


def motion_evidence(people,ball,excluded,wrists,index):
    state,pid=d.wrist_evidence(people,ball,excluded,wrists)
    if state=="NEAR":
        v=speed(index.get(ball.frame_id-1),index[ball.frame_id],pid)
        if v is not None and v>LIMIT:return "FREE",None
    return state,pid


def predict(obs):
    team={p["id"]:p["team"] for r in obs for p in r["people"] if p["team"] is not None}
    wrists={(r["frame"],p["id"]):p["wrists"] for r in obs for p in r["people"]}
    index={r["frame"]:r for r in obs}
    def sequence(rows):
        for r in rows:
            args=(r["clip"],r["frame"],r["time"])
            people=[Observation(*args,p["role"],tuple(p["box"]),"synthetic",temp_track_id=p["id"]) for p in r["people"]]
            ball=Observation(*args,"basketball",tuple(r["ball"]) if r["ball"] else None,"synthetic" if r["ball"] else "missing")
            yield people,ball
    with patch.object(fsm,"ball_evidence",lambda p,b,e:motion_evidence(p,b,e,wrists,index)):
        result=[r for _,rows in groupby(obs,key=lambda x:x["shot"]) for r in fsm.possessions(sequence(rows),team)]
    d.require([r["frame_id"] for r in result]==[r["frame"] for r in obs],"Aligned output")
    return result


def main():
    d.require(d.sha(DATA/"report.json")==PRIOR_SHA,"Prior pin")
    OUT.mkdir(parents=True,exist_ok=True)
    d.require(not any(OUT.iterdir()),"No overwrite")
    hashes={str(f):d.sha(f) for cid in f.IDS for f in [DATA/(cid+".inputs.json"),DATA/(cid+".state.json")]}
    d.write(OUT/"prereg.json",dict(FREEZE,source_hashes=hashes))
    arms=FREEZE["arms"]
    for cid in f.IDS:
        obs=d.load(DATA/(cid+".inputs.json"))
        for arm in arms:
            pred=predict(obs) if arm=="wrist_motion" else d.predict(obs,arm)
            d.write(OUT/(cid+"."+arm+".json"),pred)
    out={}
    for arm in arms:
        pooled=Counter(); per={}; strata=defaultdict(Counter)
        for cid in f.IDS:
            truth=d.load(DATA/(cid+".state.json"))
            pred=d.load(OUT/(cid+"."+arm+".json"))
            c,z=d.possession_score(pred,truth)
            per[cid]=d.metrics(c)
            pooled.update(c)
            for k,v in z.items():strata[k].update(v)
        out[arm]=dict(pooled=d.metrics(pooled),per_clip=per,strata={k:dict(v) for k,v in strata.items()})
    a,w,m=(out[key]["pooled"] for key in arms)
    out["gate_pass"]=(m["supported_recall"]-a["supported_recall"]>=.10 and m["emitted_precision"]>=a["emitted_precision"]-.01
                      and m["false_control_rate"]<=a["false_control_rate"]+.02 and m["false_control_rate"]<w["false_control_rate"]
                      and m["supported_recall"]>=w["supported_recall"]-.03)
    d.write(OUT/"report.json",out)
    print(json.dumps({k:v["pooled"] if isinstance(v,dict) else v for k,v in out.items()},sort_keys=True))


if __name__=="__main__":
    main()
