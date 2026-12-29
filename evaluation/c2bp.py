"""C2BP: two-sided measured LK support for raw proposal recovery."""
from collections import Counter
import hashlib,json
from pathlib import Path
from time import perf_counter
import av,cv2,numpy as np
from adapters.player_motion import flow_box,assignment
from evaluation import c2ay as ay,c2bj as bj,c2bl as bl,c2bn as bn,c2bo as bo
from evaluation.c2au import assess,rates,iou
from evaluation.c2bd import require,sha,write,load

OUT=Path("runs/c2bp")
OLD=Path("../c2bn/runs/c2bn/predictions.json")
ANCHORS=Path("../c2bo/runs/c2bo/predictions.json")
RAW=Path("../c2bj/runs/c2bj/raw.npz")
PINS={OLD:"a80b2dc190e84cc0cc3df0881f6e16494158c23ba4286a4ca4e541b1ff8ec95c",
      ANCHORS:"a6797a81ecea29fe98b6c3add90720023388e8851edfed103f03a5fae02777a5",
      RAW:"83086303d1eb2cae0c9d8e5072acaf64fc5a40c70eb1cccb9257b86760352465"}
TARGETS=ay.IDS[1:-1]
FREEZE=dict(scope="23 original interior exposed frames, disjoint midpoint anchors from same fixed camera. Offline noncausal diagnostic, not independent camera.",
            paths={str(k):v for k,v in PINS.items()},targets=TARGETS,anchors=bo.MIDPOINTS,
            flow="Reuse player_motion.flow_box unchanged, native grayscale every <=3 native frames. Require both forward/backward target predictions matched one-to-one IoU>=.5. No predicted-only boxes.",
            acceptance="actual raw specialist winner top100 per tile, same seam, candidate IoU>=.5 with both predicted boxes, rank by min IoU then score; court and frozen static screening; suppress overlap>=.5 against original kept or added.",
            gate=">=3 additional net matches; zero original matched pairs lost; new-candidate precision >=.80",
            cpu_limit_seconds=180,detector_forwards=0)


def steps(start,end):
    direction=3 if end>start else -3
    return list(range(start,end,direction))+[end]


def advance(grays,path,boxes,started):
    out=list(boxes)
    for a,b in zip(path,path[1:]):
        next_boxes=[]
        for box in out:
            require(perf_counter()-started<180,"CPU cap")
            moved,quality=flow_box(grays[a],grays[b],box)
            if moved is not None:next_boxes.append(moved)
        out=next_boxes
        if not out:break
    return out


def pairs(a,b):
    if not a or not b:return []
    costs=np.array([[1-iou(x,y) for y in b] for x in a])
    return [(a[i],b[j]) for i,j in assignment(costs,.5)]


def proposals(frame):
    out=[]
    for tile,region in zip(frame,ay.REGIONS,strict=True):
        boxes,scores=bj.native(tile,region)
        ids=bj.rank(scores,"player","winner")[:100]
        for b,s in zip(boxes[ids],scores[ids],strict=True):
            x,_,right,_=region
            if x>0 and b[0]-x<=6 or right<ay.WIDTH and b[2]-x>=1274:continue
            out.append((b.tolist(),float(s[0]*max(s[4:9]))))
    return out


def choose(old,raw,support,context):
    combined=list(old["boxes"]); kept=list(old["after"])
    for l,r in sorted(support,key=lambda x:-iou(*x)):
        options=[]
        for box,score in raw:
            value=min(iou(box,l),iou(box,r))
            if value<.5 or not bl.court_ok(box):continue
            if any(iou(box,combined[j][0])>=.5 for j in kept):continue
            if bn.reject(dict(n=old["n"],boxes=[(box,score)],gate=[0]),0,context):continue
            options.append((value,score,box))
        if options:
            _,score,box=max(options,key=lambda x:(x[0],x[1],tuple(x[2])))
            kept.append(len(combined));combined.append((box,score))
    return combined,kept


def capture():
    started=perf_counter();cv2.setNumThreads(2)
    for p,pin in PINS.items():require(sha(p)==pin,"Input pin")
    for name,pin in bj.PINS.items():require(sha(bj.SOURCE/name)==pin,"Source pin")
    old=load(OLD);anchors=load(ANCHORS)["rows"]
    require(tuple(r["n"] for r in old)==ay.IDS and tuple(r["n"] for r in anchors)==bo.MIDPOINTS,"Context alignment")
    old_index={r["n"]:r for r in old};anchor_index={r["n"]:r for r in anchors}
    pixel_pins={n:h for n,_,h,_ in load(bj.SOURCE/"specialist.json")["rows"]}
    pixel_pins.update({r["n"]:r["pixel_sha"] for r in anchors})
    context=load(bn.DATA);require(sha(bn.DATA)==bn.PIN,"Static context pin")
    with np.load(RAW,allow_pickle=False) as data:raw=data["rows"]
    windows=[(left,n,right,steps(left,n),steps(right,n)) for left,n,right in zip(bo.MIDPOINTS,TARGETS,bo.MIDPOINTS[1:])]
    OUT.mkdir(parents=True,exist_ok=False);write(OUT/"prereg.json",FREEZE)
    result=[];grays={};idx=0
    with av.open(str(bj.SOURCE/"img1.mp4")) as video:
        for n,f in enumerate(video.decode(video.streams.video[0]),1):
            require(f.pts==(n-1)*512,"Native time")
            require(perf_counter()-started<180,"CPU cap")
            left,target,right,forward,backward=windows[idx]
            if n not in forward and n not in backward:continue
            rgb=f.to_ndarray(format="rgb24")
            if n in pixel_pins:require(hashlib.sha256(rgb.tobytes()).hexdigest()==pixel_pins[n],"Exact endpoint/target pixels")
            grays[n]=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
            if n!=right:continue
            a,b=anchor_index[left],anchor_index[right]
            fwd=advance(grays,forward,[a["boxes"][j][0] for j in a["static"]],started)
            back=advance(grays,backward,[b["boxes"][j][0] for j in b["static"]],started)
            support=pairs(fwd,back);base=old_index[target]
            merged,kept=choose(base,proposals(raw[ay.IDS.index(target)]),support,context)
            result.append(dict(n=target,boxes=merged,original=base["after"],kept=kept,
                               original_length=len(base["boxes"]),forward=len(fwd),backward=len(back),paired=len(support)))
            idx+=1
            if idx==len(windows):break
            grays={right:grays[right]}
    require(tuple(r["n"] for r in result)==TARGETS,"Full target coverage")
    write(OUT/"predictions.json",dict(rows=result,seconds=perf_counter()-started))
    write(OUT/"seal.json",dict(pred_sha=sha(OUT/"predictions.json"),prereg_sha=sha(OUT/"prereg.json")))


def score():
    seal=load(OUT/"seal.json");require(seal["pred_sha"]==sha(OUT/"predictions.json"),"Sealed cache")
    cache=load(OUT/"predictions.json");refs=ay.parse_roles((bj.SOURCE/"roles.csv").read_text())
    before=Counter();after=Counter();lost=0;added=0;new_tp=0;flow=Counter()
    for row in cache["rows"]:
        gt={k:(str(role),box) for k,(role,box) in refs[row["n"]].items() if role[0]!="BALL"}
        c,m=assess(gt,row["boxes"],row["original"]);d,n=assess(gt,row["boxes"],row["kept"])
        before.update(c);after.update(d);lost+=sum(j!=n.get(i) for i,j in m.items())
        added+=len(row["kept"])-len(row["original"])
        new_tp+=sum(j>=row["original_length"] for j in n.values())
        for k in ("forward","backward","paired"):flow[k]+=row[k]
    result=dict(baseline=rates(before),rescue=rates(after),lost_original_matches=lost,added=added,new_tp=new_tp,
                added_precision=new_tp/added if added else None,flow=dict(flow),seconds=cache["seconds"],seal=seal)
    result["gate_pass"]=after["tp"]-before["tp"]>=3 and lost==0 and (result["added_precision"] or 0)>=.8
    write(OUT/"report.json",result);print(json.dumps(result,sort_keys=True))


if __name__=="__main__":
    capture();score()
