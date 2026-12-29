"""C2BQ: one fixed lower class-specific ball confidence with inactive-role veto."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from evaluation import c2ay as ay,c2bj as bj
from evaluation.c2bd import require,sha,write,load

OUT=Path("runs/c2bq")
RAW=Path("../c2bj/runs/c2bj/raw.npz")
ROLE=Path("../c2bn/runs/c2bn/predictions.json")
RAW_SHA="83086303d1eb2cae0c9d8e5072acaf64fc5a40c70eb1cccb9257b86760352465"
ROLE_SHA="a80b2dc190e84cc0cc3df0881f6e16494158c23ba4286a4ca4e541b1ff8ec95c"
FREEZE=dict(scope="Exposed indoor 25 frames, published ball locations with unknown visibility. No deployment claims.",
            raw_sha=RAW_SHA,role_sha=ROLE_SHA,
            arms=["original specialist .35 winner","class-specific top100/tile .15","same .15 with inactive-role veto"],
            threshold=.15,rule="Existing native mapping and seam; class0 objectness times probability even if class not winner; highest score stable. Veto only when center inside static-rejected player box and no retained player box contains center. No ball-floor homography.",
            gate=">=15/25 location hits within16 native px and >=80% emitted-hit precision; no threshold sweep, no model rerun")


def contains(player,ball):
    u,v=(ball[0]+ball[2])/2,(ball[1]+ball[3])/2
    return player[0]<=u<=player[2] and player[1]<=v<=player[3]


def veto(ball,inactive,active):
    return any(contains(p,ball) for p in inactive) and not any(contains(p,ball) for p in active)


def candidates(raw):
    out=[]
    for tile,region in zip(raw,ay.REGIONS,strict=True):
        boxes,scores=bj.native(tile,region)
        x,_,right,_=region
        for j in bj.rank(scores,"ball","specific")[:100]:
            b=boxes[j];score=float(scores[j,0]*scores[j,1])
            if score<.15:continue
            if (x>0 and b[0]-x<=6) or (right<ay.WIDTH and b[2]-x>=1274):continue
            out.append((b.tolist(),score))
    return out


def winner(rows):
    return max(rows,key=lambda x:x[1]) if rows else None


def main():
    require(sha(RAW)==RAW_SHA and sha(ROLE)==ROLE_SHA,"Pinned inputs")
    for name,pin in bj.PINS.items():require(sha(bj.SOURCE/name)==pin,"Source pin")
    role=load(ROLE);old=load(bj.SOURCE/"specialist.json")["rows"]
    require(tuple(x["n"] for x in role)==ay.IDS and tuple(x[0] for x in old)==ay.IDS,"Exact sample")
    with np.load(RAW,allow_pickle=False) as a:raw=a["rows"]
    OUT.mkdir(parents=True,exist_ok=False);write(OUT/"prereg.json",FREEZE)
    rows=[]
    for r,(n,_,_,tiles),f in zip(role,old,raw,strict=True):
        base=ay.merge(tiles,"basketball")
        lower=candidates(f)
        keep=set(r["after"])
        active=[r["boxes"][j][0] for j in keep]
        inactive=[r["boxes"][j][0] for j in r["before"] if j not in keep]
        gate=[z for z in lower if not veto(z[0],inactive,active)]
        rows.append(dict(n=n,base=base,lower=lower,gate=gate))
    write(OUT/"predictions.json",rows)
    refs=ay.parse_roles((bj.SOURCE/"roles.csv").read_text());total={k:Counter() for k in ("base","lower","gate")}
    for row in load(OUT/"predictions.json"):
        ref=refs[row["n"]][10][1]
        for k in total:
            c=total[k];p=row[k];selected=winner(p);c["proposals"]+=len(p)
            if p:c["oracle_hit"]+=bj.ball(ref,np.array([z[0] for z in p]))
            if selected:c["hit" if bj.ball(ref,np.array([selected[0]])) else "wrong"]+=1
            else:c["missing"]+=1
    r={}
    for k,c in total.items():
        emitted=c["hit"]+c["wrong"]
        p=c["hit"]/emitted if emitted else None
        r[k]=dict(hit=c["hit"],wrong=c["wrong"],missing=c["missing"],oracle_hit=c["oracle_hit"],proposals=c["proposals"],precision=p,
                  gate=c["hit"]>=15 and (p or 0)>=.8)
    require(r["base"]["hit"]==4 and r["base"]["wrong"]==0 and r["base"]["missing"]==21,"Baseline parity")
    write(OUT/"report.json",r);print(json.dumps(r,sort_keys=True))


if __name__=="__main__":
    main()
