"""C2BN: fixed offline long-duration static occupancy near the far sideline."""
from collections import Counter
import json
from pathlib import Path
from time import perf_counter
from math import hypot
from evaluation import c2ay as ay,c2bj as bj,c2bl as bl
from evaluation.c2au import assess,rates,iou
from evaluation.c2bd import require,sha,write,load

OUT=Path("runs/c2bn")
DATA=Path("../c2bl/runs/c2bl/predictions.json")
PIN="ed26e63d9c7b7137e0fa468da3fc3abd3f75d597bf6ffa0ef4590a17efe225fe"
FAR_Y=69*1080/332
FREEZE=dict(scope="Exposed fixed indoor sample. Offline, noncausal 30-second occupancy; no actual track or identity guarantee.",
            input_sha=PIN,gate="Only prior court-kept boxes whose foot y <= visually fixed far line + .5 box height. A location recurring in >=10 distinct sampled frames spanning >=12s, IoU>=.5, footpoint distance <=.25 min height, height ratio >=.75 is flagged.",
            success="at least 30% fewer unmatched predictions and precision >=.60, no more than two lost original matched pairs, diagnostic only; no threshold sweeps",
            ids=ay.IDS)


def near_far(box):
    return box[3]<=FAR_Y+.5*(box[3]-box[1])


def static_match(a,b):
    ha,hb=a[3]-a[1],b[3]-b[1]
    distance=hypot((a[0]+a[2]-b[0]-b[2])/2,a[3]-b[3])
    return near_far(b) and min(ha,hb)>=.75*max(ha,hb) and distance<=.25*min(ha,hb) and iou(a,b)>=.5


def reject(row,j,allrows):
    box=row["boxes"][j][0]
    if not near_far(box):return False
    hits=[]
    for other in allrows:
        if any(static_match(box,other["boxes"][k][0]) for k in other["gate"]):
            hits.append(other["n"])
    return len(set(hits))>=10 and max(hits)-min(hits)>=360


def main():
    started=perf_counter()
    require(sha(DATA)==PIN,"Frozen input")
    for name,p in bj.PINS.items():require(sha(bj.SOURCE/name)==p,"Source pin")
    rows=load(DATA);require(tuple(r["n"] for r in rows)==ay.IDS,"Frozen frames")
    OUT.mkdir(parents=True,exist_ok=False);write(OUT/"prereg.json",FREEZE)
    pred=[]
    for r in rows:
        kept=[j for j in r["gate"] if not reject(r,j,rows)]
        pred.append(dict(n=r["n"],boxes=r["boxes"],before=r["gate"],after=kept))
    write(OUT/"predictions.json",pred)
    refs=ay.parse_roles((bj.SOURCE/"roles.csv").read_text())
    a=Counter();b=Counter();lost=0
    for r in load(OUT/"predictions.json"):
        gt={k:(str(role),box) for k,(role,box) in refs[r["n"]].items() if role[0]!="BALL"}
        c,m=assess(gt,r["boxes"],r["before"]);d,n=assess(gt,r["boxes"],r["after"])
        a.update(c);b.update(d)
        lost+=sum(j!=n.get(i) for i,j in m.items())
    require((a["tp"],a["fp"],a["fn"])==(222,215,28),"Baseline parity")
    result=dict(baseline=rates(a),static=rates(b),lost_original_matches=lost,
                fp_reduction=(a["fp"]-b["fp"])/a["fp"],elapsed_s=perf_counter()-started)
    result["gate_pass"]=result["fp_reduction"]>=.3 and result["static"]["precision"]>=.6 and lost<=2
    write(OUT/"report.json",result);print(json.dumps(result,sort_keys=True))


if __name__=="__main__":
    main()
