"""C2BR: frozen synthetic ball domain check; no real-game claim or fit."""
from collections import Counter
import hashlib,json,random,tarfile
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import av,numpy as np
from evaluation import c2az as z
from evaluation.c2bd import require,sha,write,load

OUT=Path("runs/c2br-verified-runtime")
SOURCE=Path("../c2bq/runs/c2br-source")
ARCH=Path("../c2bc/runs/sim2rim-research/val_shard_0001.tar.gz")
ARCH_SHA="36f56069fb460bf785b4b06097ef2581da9a7c40005b734a031a001e40997e0a"
CLIPS={"val_clip_0130004":"ad73747884d44cee7a2290484c6a4c37e1d7bca4de06476adb7d9676601929fc",
       "val_clip_0140003":"e9eaf7c1c536241234d47bb89c09ef7791520a6fcdf03437caf90e1958400f11"}
GRID=tuple((x,y) for y in z.anchors(720) for x in z.anchors(1280))
FREEZE=dict(scope="Two publisher-rendered FIBA validation clips, size-selected. Exposed event diagnostics, not real-world.",
 source_revision="50f1b84c1645356bb713a9944f9be30e6bd72103",source_sha=CLIPS,annotation_sha=ARCH_SHA,
 sample="25 visibility=1 in_frame positive-pixel and 15 zero-visible-pixel frames per clip, seed5729; exclude visibility=0 & positive pixels",
 ball="AL-complete checkpoint, native BGR float32 640 tiles, .35 global max valid objectness*class, projected center 16px",
 grid=GRID,max_forwards=480,cap_seconds=120,gate=">=80% visible hit, >=80% emitted precision, <=5% no-visible-ball alarm; no training or adoption")


def label_group(b):
    if b["visible_pixels"]==0:return "absent"
    if b["visibility"]==1 and b["in_frame"] and 0<=b["uv"][0]<1280 and 0<=b["uv"][1]<720:return "visible"
    return "unknown"


def labels():
    require(sha(ARCH)==ARCH_SHA,"Labels pin")
    found={}
    with tarfile.open(ARCH,"r|gz") as tar:
        for m in tar:
            cid=m.name.split("/")[0]
            if cid not in CLIPS or m.name!=cid+"/labels/master.jsonl":continue
            require(m.isfile() and 0<m.size<40_000_000,"Safe member")
            records=[json.loads(row) for row in tar.extractfile(m)]
            require([r["frame"] for r in records]==list(range(900)),"Label alignment")
            rng=random.Random(5729)
            pos=[r for r in records if label_group(r["ball"])=="visible"]
            absent=[r for r in records if label_group(r["ball"])=="absent"]
            chosen=rng.sample(pos,25)+rng.sample(absent,15)
            found[cid]=[dict(frame=r["frame"],status=label_group(r["ball"]),center=r["ball"]["uv"] if label_group(r["ball"])=="visible" else None,
                             in_frame=r["ball"]["in_frame"],diameter=2*r["ball"]["radius_px"] if label_group(r["ball"])=="visible" else None)
                        for r in sorted(chosen,key=lambda x:x["frame"])]
    require(set(found)==set(CLIPS),"Selected clips")
    return found


def select(outputs):
    best=None
    for offset,(g,raw) in zip(GRID,outputs,strict=True):
        require(offset==g and raw.shape==(8400,6) and raw.dtype==np.float32 and np.isfinite(raw).all(),"Tile")
        xy,wh,pc=raw[:,:2],raw[:,2:4],raw[:,4:]
        require(((pc>=0)&(pc<=1)).all(),"Probabilities")
        valid=((xy>=0)&(xy<640)&(wh>0)&(wh<=640)).all(1)
        s=np.where(valid,pc[:,0]*pc[:,1],np.float32(-1))
        j=int(s.argmax())
        if s[j]>=np.float32(.35) and (best is None or float(s[j])>best[2]):
            best=[float(xy[j,0])+g[0],float(xy[j,1])+g[1],float(s[j])]
    return best


def capture():
    import sys,torch
    sys.path.insert(0,str(z.UPSTREAM.resolve()))
    from evaluation import c2aq,trainable_ball_trial as trial
    arm="AL-complete"
    require(torch.cuda.is_available(),"CUDA unavailable")
    for cid,p in CLIPS.items():require(sha(SOURCE/(cid+".mp4"))==p,"Video pin")
    require(sha(z.CHECKPOINTS[arm])==z.ARMS[arm] and sha(z.BASE)==trial.WEIGHTS_SHA,"Weights pin")
    OUT.mkdir(parents=True,exist_ok=False);write(OUT/"prereg.json",FREEZE)
    truth=labels();write(OUT/"truth.json",truth)
    selected={cid:{r["frame"] for r in rows} for cid,rows in truth.items()}
    deps=SimpleNamespace(trial=trial,torch=torch,device=torch.device("cuda"),upstream=z.UPSTREAM,base=z.BASE,
                         checkpoint_bytes=lambda a:z.CHECKPOINTS[a].read_bytes())
    backend=c2aq._Backend(arm,deps);calls=0;out=[];start=perf_counter()
    try:
        backend.start()
        for cid,ids in selected.items():
            seen=[]
            with av.open(str(SOURCE/(cid+".mp4"))) as video:
                stream=video.streams.video[0]
                require((stream.width,stream.height)==(1280,720) and not video.streams.audio,"Synthetic video-only raster")
                for n,f in enumerate(video.decode(stream)):
                    require(abs(float(f.time)-n/30)<.002,"Frame clock")
                    if n not in ids:continue
                    rgb=f.to_ndarray(format="rgb24");bgr=np.ascontiguousarray(rgb[:,:,::-1])
                    def outputs():
                        nonlocal calls
                        for x,y in GRID:
                            require(calls<480 and perf_counter()-start<120,"Bounded forward/time")
                            tile=bgr[y:y+640,x:x+640].transpose(2,0,1).astype(np.float32)
                            raw=backend.decode(tile);calls+=1
                            yield (x,y),raw
                    p=select(outputs());seen.append(n)
                    out.append(dict(clip=cid,frame=n,pts=f.pts,rgb_sha=hashlib.sha256(rgb.tobytes()).hexdigest(),winner=p))
                require(n==899 and set(seen)==ids,"Sample coverage")
        require(calls==480,"Forward budget")
        peak=torch.cuda.max_memory_reserved()/2**20
    finally:backend.close()
    write(OUT/"predictions.json",dict(rows=out,calls=calls,seconds=perf_counter()-start,peak_reserved_mib=peak))
    write(OUT/"seal.json",dict(pred_sha=sha(OUT/"predictions.json"),truth_sha=sha(OUT/"truth.json"),prereg_sha=sha(OUT/"prereg.json")))


def score():
    seal=load(OUT/"seal.json")
    require(seal["pred_sha"]==sha(OUT/"predictions.json") and seal["truth_sha"]==sha(OUT/"truth.json"),"Seal")
    labels={(cid,r["frame"]):r for cid,rs in load(OUT/"truth.json").items() for r in rs}
    pred=load(OUT/"predictions.json");total=Counter();per={cid:Counter() for cid in CLIPS}
    errors=[];diameters=[]
    for row in pred["rows"]:
        g=labels[(row["clip"],row["frame"])]
        p=row["winner"];c=per[row["clip"]];c[g["status"]]+=1
        if g["status"]=="absent":
            c["alarm"]+=p is not None;c["out_of_frame_absence"]+=not g["in_frame"];continue
        diameters.append(g["diameter"])
        if p is None:c["missing"]+=1;continue
        e=float(np.linalg.norm(np.array(p[:2])-g["center"]));errors.append(e)
        c["hit" if e<=16 else "wrong"]+=1
    for c in per.values():total.update(c)
    emit=total["hit"]+total["wrong"]+total["alarm"]
    result=dict(counts=dict(total),per_clip={k:dict(v) for k,v in per.items()},visible_hit_rate=total["hit"]/50,
                emitted_precision=total["hit"]/emit if emit else None,absent_alarm_rate=total["alarm"]/30,
                visible_median_diameter=float(np.median(diameters)),median_emitted_error=float(np.median(errors)) if errors else None,
                calls=pred["calls"],seconds=pred["seconds"],peak_reserved_mib=pred["peak_reserved_mib"],seal=seal)
    result["gate_pass"]=result["visible_hit_rate"]>=.8 and (result["emitted_precision"] or 0)>=.8 and result["absent_alarm_rate"]<=.05
    write(OUT/"report.json",result);print(json.dumps(result,sort_keys=True))


if __name__=="__main__":
    capture();score()
