"""C2BL: static panorama court boundary and one C2AU-style cached recovery."""
from collections import Counter
import json
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
from evaluation import c2ay as ay,c2bj as bj
from evaluation.c2au import assess,rates,iou
from evaluation.c2bd import require,sha,write,load

OUT=Path("runs/c2bl")
DATA=Path("../c2bj/runs/c2bj")
PHOTO=bj.SOURCE/"frame1.png"
PHOTO_SHA="14934149fa57b15c33d19105ea7a3632c4c2dcb00f88dd92020cf2bbf7c1dbc3"
RAW_SHA="83086303d1eb2cae0c9d8e5072acaf64fc5a40c70eb1cccb9257b86760352465"
# Approximate white playing-court line intersections read visually from the
# unmarked 1920x332 first-frame thumbnail; not a metric court calibration.
CORNERS=((25,292),(700,69),(1234,69),(1918,301))
POLY=np.float32([[x*6242/1920,y*1080/332] for x,y in CORNERS])
FREEZE=dict(scope="Same exposed indoor fixed panorama. Approximate visually read court lines, not metric calibration or surveyed truth.",
            image_sha=PHOTO_SHA,thumbnail_shape=[1920,332],corners=CORNERS,
            gate="signed footpoint distance >= -0.5 box height, conservative boundary; same fixed geometry all frames",
            rescue="exact prior C2AU .25<=score<.5; top100 specialist winner rows per tile; same seam rejection; append descending score with IoU<.5 to every kept box; preserve original surviving rows",
            raw_sha=RAW_SHA,ids=ay.IDS,success=">=90% achieved player recall and >=80% precision; <=2 lost original matched pairs. Diagnostic only; no promotion.")


def court_ok(box):
    l,t,r,b=map(float,box)
    require(0<=l<r<=6242 and 0<=t<b<=1080,"Valid native box")
    distance=cv2.pointPolygonTest(POLY,((l+r)/2,b),True)
    return distance>=-.5*(b-t)


def low_rows(frame):
    output=[]
    for tile,region in zip(frame,ay.REGIONS,strict=True):
        boxes,scores=bj.native(tile,region)
        ranked=bj.rank(scores,"player","winner")[:100]
        prob=scores[ranked,0]*scores[ranked,1:][:,range(3,8)].max(axis=1)
        for b,s in zip(boxes[ranked],prob,strict=True):
            x,_,right,_=region
            if (x>0 and b[0]-x<=6) or (right<ay.WIDTH and b[2]-x>=1274):continue
            if .25<=float(s)<.5:output.append((b.tolist(),float(s)))
    return output


def rescue(old,low):
    combined=list(old)
    gate=[i for i,(b,_) in enumerate(old) if court_ok(b)]
    kept=list(gate)
    for box,score in sorted(low,key=lambda v:(-v[1],tuple(v[0]))):
        require(.25<=score<.5,"Fixed score band")
        if not court_ok(box) or any(iou(box,combined[i][0])>=.5 for i in kept):continue
        kept.append(len(combined));combined.append((box,score))
    return combined,gate,kept


def main():
    started=perf_counter()
    require(sha(PHOTO)==PHOTO_SHA and sha(DATA/"raw.npz")==RAW_SHA,"Image and raw pins")
    for name,pin in bj.PINS.items():require(sha(bj.SOURCE/name)==pin,"Source pin")
    img=cv2.imread(str(PHOTO))
    require(img is not None and img.shape[:2]==(332,1920),"Reference image shape")
    old=load(bj.SOURCE/"specialist.json")["rows"]
    require(tuple(r[0] for r in old)==ay.IDS,"Frozen samples")
    with np.load(DATA/"raw.npz",allow_pickle=False) as a:raw=a["rows"]
    OUT.mkdir(parents=True,exist_ok=False);write(OUT/"prereg.json",FREEZE)
    predictions=[]
    for (n,_,_,tiles),frame in zip(old,raw,strict=True):
        original=ay.merge(tiles,"player")
        combined,gate,kept=rescue(original,low_rows(frame))
        predictions.append(dict(n=n,original=len(original),boxes=combined,gate=gate,kept=kept))
    write(OUT/"predictions.json",predictions)
    refs=ay.parse_roles((bj.SOURCE/"roles.csv").read_text())
    totals={k:Counter() for k in ("baseline","court","rescue")}
    changes=Counter()
    for row in load(OUT/"predictions.json"):
        n=row["n"]; b=row["boxes"]
        gt={k:(str(role),box) for k,(role,box) in refs[n].items() if role[0]!="BALL"}
        matches={}
        for name,ids in (("baseline",range(row["original"])),("court",row["gate"]),("rescue",row["kept"])):
            c,m=assess(gt,b,ids);totals[name].update(c);matches[name]=m
        changes["court_original_lost"]+=sum(j!=matches["court"].get(i) for i,j in matches["baseline"].items())
        changes["rescue_original_lost"]+=sum(j!=matches["rescue"].get(i) for i,j in matches["baseline"].items())
        changes["new_candidates"]+=len(row["kept"])-len(row["gate"])
    r={k:rates(v) for k,v in totals.items()}
    require((r["baseline"]["tp"],r["baseline"]["fp"],r["baseline"]["fn"])==(222,244,28),"Baseline parity")
    r["changes"]=dict(changes)
    r["gate_pass"]=r["rescue"]["recall"]>=.9 and r["rescue"]["precision"]>=.8 and changes["rescue_original_lost"]<=2
    r["elapsed_s"]=perf_counter()-started
    write(OUT/"report.json",r);print(json.dumps(r,sort_keys=True))


if __name__=="__main__":
    main()
