"""C2BM: blinded visual error audit, no inference or model change."""
from collections import Counter,defaultdict
import hashlib,json,random
from pathlib import Path

import av
from PIL import Image,ImageDraw
from evaluation import c2ay as ay,c2bj as bj
from evaluation.c2au import assess,iou
from evaluation.c2bd import require,sha,write,load

OUT=Path("runs/c2bm")
PRED=Path("../c2bl/runs/c2bl/predictions.json")
PIN="ed26e63d9c7b7137e0fa468da3fc3abd3f75d597bf6ffa0ef4590a17efe225fe"
N_FP,N_TP,SEED=32,16,5729
LABELS={"player_like","official","bench_staff","spectator","other","ambiguous"}
FREEZE=dict(scope="One exposed indoor camera, balanced blinded observation sample, not independent people or re-labeling",
            predictions_sha=PIN,seed=SEED,unmatched=N_FP,matched_controls=N_TP,
            labels=sorted(LABELS),context="target yellow box; enlarged local view, hidden matching status and score",
            duplicate="unmatched max IoU>=.5 with any published player ref; report separately from visual label",
            no_training=True)


def choose(pool):
    rng=random.Random(SEED)
    a=[v for v in pool if not v["matched"]];b=[v for v in pool if v["matched"]]
    result=rng.sample(a,N_FP)+rng.sample(b,N_TP)
    rng.shuffle(result)
    return [dict(v,id=i) for i,v in enumerate(result,1)]


def panel(image,box,number):
    l,t,r,b=box;h=b-t;w=r-l;cx=(l+r)/2;cy=(t+b)/2
    # Enough local context for posture, uniform, and nearby humans.
    halfx=max(w*1.4,h*1.12);halfy=h*.85
    a=max(0,int(cx-halfx));u=max(0,int(cy-halfy))
    c=min(image.width,int(cx+halfx+1));v=min(image.height,int(cy+halfy+1))
    crop=image.crop((a,u,c,v))
    draw=ImageDraw.Draw(crop)
    draw.rectangle((l-a,t-u,r-a,b-u),outline="yellow",width=max(2,round(h*.02)))
    crop.thumbnail((350,245))
    tile=Image.new("RGB",(360,275),(18,18,18));tile.paste(crop,((360-crop.width)//2,25))
    ImageDraw.Draw(tile).text((8,5),f"{number:02d}",fill="white")
    return tile


def build():
    require(sha(PRED)==PIN,"Prediction pin")
    for name,pin in bj.PINS.items():require(sha(bj.SOURCE/name)==pin,"Source pin")
    rows=load(PRED);refs=ay.parse_roles((bj.SOURCE/"roles.csv").read_text())
    all_rows=[]
    for row in rows:
        n=row["n"];gt={k:(str(role),box) for k,(role,box) in refs[n].items() if role[0]!="BALL"}
        _,m=assess(gt,row["boxes"],row["gate"])
        for j in row["gate"]:
            box,score=row["boxes"][j]
            all_rows.append(dict(n=n,j=j,box=box,matched=j in m.values(),
                                max_iou=max(iou(box,g[1]) for g in gt.values())))
    require(sum(v["matched"] for v in all_rows)==222 and len(all_rows)==437,"Court baseline")
    OUT.mkdir(parents=True,exist_ok=False);write(OUT/"prereg.json",FREEZE)
    chosen=choose(all_rows);write(OUT/"hidden_manifest.json",chosen)
    pins=bj.frame_pins(load(bj.SOURCE/"specialist.json")["rows"])
    by=defaultdict(list)
    for x in chosen:by[x["n"]].append(x)
    tiles={}
    with av.open(str(bj.SOURCE/"img1.mp4")) as video:
        for n,f in enumerate(video.decode(video.streams.video[0]),1):
            if n not in by:continue
            rgb=f.to_ndarray(format="rgb24")
            require(pins[n]==(f.pts,hashlib.sha256(rgb.tobytes()).hexdigest()),"Exact native pixels")
            img=Image.fromarray(rgb)
            for v in by[n]:tiles[v["id"]]=panel(img,v["box"],v["id"])
    require(set(tiles)==set(range(1,49)),"Sample coverage")
    for page in range(4):
        sheet=Image.new("RGB",(1440,825),(12,12,12))
        for i in range(12):sheet.paste(tiles[1+page*12+i],((i%4)*360,(i//4)*275))
        with (OUT/f"sheet_{page+1}.png").open("xb") as f:sheet.save(f,"PNG")
    print("Blinded sheets ready; do not inspect hidden manifest before labeling.")


def classify_summary(manifest, labels):
    require(set(labels)=={str(x["id"]) for x in manifest} and set(labels.values())<=LABELS,"Complete valid labels")
    result={}
    for name,matched in (("unmatched",False),("matched",True)):
        group=[r for r in manifest if r["matched"]==matched]
        result[name]=dict(Counter(labels[str(x["id"])] for x in group))
        result[name+"_iou_half"]=sum(x["max_iou"]>=.5 for x in group)
    return result


def reveal():
    labels=load(OUT/"blind_labels.json")
    result=classify_summary(load(OUT/"hidden_manifest.json"),labels)
    write(OUT/"report.json",result);print(json.dumps(result,sort_keys=True))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--reveal"]:reveal()
    elif not sys.argv[1:]:build()
    else:raise SystemExit("Expected --reveal or no args")
