"""C.2AJ: authentic YOLOX-S masked-supervision feasibility trial.

Requires the pinned official source/weights and verified local development data.
No production integration. Exactly one outer fold, two matched arms.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluation.hard_negative_queue import file_sha, digest_bytes

UPSTREAM="e1052df71842031413f6030723c3607b839c80ce"
HEAD_SHA="2f6b9dc352768c7f089b832ace8d8f74e97555d115a732dd2f86af6c8af7a376"
WEIGHTS_SHA="f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30"
MANIFEST_SHA="99ff1fd94ad28083be67ac8998ad33da185d62f8f44bac1efdf02017dfee4320"
BOX_SHA="a8239652bbbeee48f27d39e7ef7f37fa45eed3c737c56ba7f88f2670f6a80ff7"
NEG_SHA="eb0c596a69361766c589567ec159dc2fa10be773983c29827e128cda939fd7ea"
PLAN_SHA="612ddadfafcfdc4f71e22d549c6e0c87bec0d7dc6fb04a11a10fbc14ebf63070"
GIB=1024**3
SEED=5729
HELD=0 # game 4, largest original partial cohort (29), 20 verified negatives.


def require(ok,message):
    if not ok: raise ValueError(message)


def pinned(path,digest):
    require(file_sha(path)==digest,f"Input pin differs: {path.name}")
    return json.loads(path.read_bytes())


def obj_terms(logits, targets, positive, *, full_positive=False):
    """Per-anchor weights: unknown cells get zero direct gradient.

    The upstream sums and divides by max(num_fg,1). Normalize the verified
    background contribution to its mean, independent of anchor count.
    """
    require(logits.shape==targets.shape and logits.ndim==2 and len(positive)==logits.shape[0],
            "Invalid objectness shapes")
    require(bool(((targets==0)|(targets==1)).all()),"Expected binary assignment targets")
    positive=positive.to(device=logits.device,dtype=torch.bool)
    fg=targets==1
    require(bool((fg.any(1)==positive).all()),"Missing foreground or contradictory background")
    neg=(~positive)[:,None].expand_as(fg)
    n_fg=fg.sum().clamp(min=1).float()
    n_bg=neg.sum().clamp(min=1).float()
    # float32 BCE even when forward uses autocast; ignored gradients exactly zero
    losses=F.binary_cross_entropy_with_logits(logits.float(),targets.float(),reduction="none")
    weight=fg.float()+neg.float()*(n_fg/n_bg)
    if full_positive:
        weight=weight+float(full_positive)*(positive[:,None] & ~fg).float()
    return losses*weight


def create_model(upstream, weights, *, full_positive=False):
    from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead
    import inspect
    require(Path(inspect.getfile(YOLOXHead)).resolve()==(upstream/"yolox/models/yolo_head.py").resolve(),"Wrong upstream module")
    require(file_sha(upstream/"yolox/models/yolo_head.py")==HEAD_SHA,"Upstream loss implementation changed")
    require(file_sha(weights)==WEIGHTS_SHA,"Checkpoint changed")
    require(subprocess.check_output(["git","-C",str(upstream),"rev-parse","HEAD"],text=True).strip()==UPSTREAM,"Upstream pin")
    # Read class tuple as source text; verify index independently before slicing.
    import ast
    tree=ast.parse((upstream/"yolox/data/datasets/coco_classes.py").read_text())
    tuples=[ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)]
    classes=next(x for x in tuples if isinstance(x,tuple) and len(x)==80)
    require(classes[32]=="sports ball","COCO class mapping differs")

    class ScopedBCE(nn.Module):
        def __init__(self):
            super().__init__()
            self.positive=None;self.calls=0;self.foreground=0
        def forward(self,logits,targets):
            if self.positive is None:raise RuntimeError("No scoped loss policy")
            self.calls+=1
            if self.calls==1:
                b=len(self.positive)
                require(logits.shape==targets.shape and logits.shape[1:]==(1,) and logits.shape[0]%b==0,
                        "Unexpected upstream objectness call")
                self.foreground=int((targets==1).sum().item())
                return obj_terms(logits.reshape(b,-1),targets.reshape(b,-1),self.positive,full_positive=full_positive).reshape_as(logits)
            if self.calls!=2:raise RuntimeError("Unexpected upstream class BCE call")
            return F.binary_cross_entropy_with_logits(logits.float(),targets.float(),reduction="none")

    class MaskedHead(YOLOXHead):
        def __init__(self):
            super().__init__(1,.5,in_channels=[256,512,1024])
            self.bcewithlog_loss=ScopedBCE()
            self.allowed_policy=None
        def get_losses(self,imgs,x_shifts,y_shifts,expanded_strides,labels,outputs,origin_preds,dtype):
            require(self.allowed_policy is not None,"Explicit per-image supervision required")
            positive=(labels[:,:,:5].sum(-1)>0).any(-1)
            require(bool((positive==self.allowed_policy).all()),"Label/policy mismatch")
            self.bcewithlog_loss.positive=positive
            self.bcewithlog_loss.calls=0
            try:
                result=super().get_losses(imgs,x_shifts,y_shifts,expanded_strides,labels,outputs,origin_preds,dtype)
                require(self.bcewithlog_loss.calls==2,"Loss call sequence changed")
                return result
            finally:
                self.bcewithlog_loss.positive=None
                self.allowed_policy=None
        def get_assignments(self,*args,**kw):
            # Old release's internal probability BCE is not autocast-safe.
            # Reject automatic CPU fallback instead of hiding an OOM.
            if kw.get("mode")=="cpu" or (len(args)>14 and args[-1]=="cpu"):
                raise RuntimeError("Upstream assignment fallback prohibited in bounded trial")
            a=list(args)
            for i in range(3,min(12,len(a))):
                if isinstance(a[i],torch.Tensor):a[i]=a[i].float()
            # Assignment is no_grad in the upstream implementation.
            with torch.autocast(device_type=a[3].device.type,enabled=False):
                return super().get_assignments(*a,**kw)

    model=YOLOX(YOLOPAFPN(.33,.5,in_channels=[256,512,1024]),MaskedHead())
    for m in model.modules():
        if isinstance(m,nn.BatchNorm2d):m.eps=1e-3;m.momentum=.03
    state=torch.load(weights,map_location="cpu",weights_only=True)["model"]
    for i in range(3):
        for suffix in ("weight","bias"):
            k=f"head.cls_preds.{i}.{suffix}"
            require(state[k].shape[0]==80,"Checkpoint class dimensions")
            state[k]=state[k][32:33].clone()
    model.load_state_dict(state,strict=True)
    return model


def pack_boxes(boxes):
    t=np.zeros((16,5),np.float32)
    require(len(boxes)<=len(t),"Too many boxes")
    for i,(x,y,w,h) in enumerate(boxes):
        require(0<=x<x+w<=640 and 0<=y<y+h<=640 and w>0 and h>0,"Invalid crop box")
        t[i]=[0,x+w/2,y+h/2,w,h]
    return t


def origin(box,key):
    offsets=[]
    for axis,limit in enumerate((1920,1080)):
        a,b=box[axis],box[axis+2]
        require(type(a)==int and type(b)==int and 0<=a<b<=limit and b-a<=640,"Invalid native box")
        margin=min(24,a,limit-b,(640-b+a)//2)
        lo=max(0,b+margin-640);hi=min(limit-640,a-margin)
        n=int(sha256(f"ball-v1/{key}/{axis}".encode()).hexdigest(),16)
        offsets.append(lo+n%(hi-lo+1))
    x,y=offsets;a,b,c,d=box
    return x,y,[a-x,b-y,c-a,d-b]


class Dataset:
    def __init__(self,base):
        self.base=base
        self.oldroot=base/"basketball-vision-ai/runs/datasets/ball-v2"
        self.newroot=base/"c2ag/runs/c2ag/review"
        self.negroot=base/"c2w/runs/c2w/review"
        m=pinned(self.oldroot/"manifest.json",MANIFEST_SHA)
        n=pinned(self.newroot/"review-summary.json",BOX_SHA)
        p=pinned(base/"c2z/runs/c2z/plan.json",NEG_SHA)
        self.plan=pinned(base/"c2ai/runs/c2ai/eligibility.json",PLAN_SHA)
        require(self.plan["fit_authorized"] is False,"Expected plan-only parent")
        coco=pinned(self.oldroot/"annotations/instances_train2017.json",m["coco_sha256"])
        images={i["id"]:i for i in coco["images"]};labels={a["image_id"]:a["bbox"] for a in coco["annotations"]}
        require(len(images)==630 and len(labels)==626,"Unexpected old corpus")
        self.rows={"old_positive":{},"new_positive":{},"verified_background":{},"old_absence":{}}
        for policy,plan_key in (("old_positive","old_positive"),("old_absence","excluded_old_absence")):
            for item in self.plan[plan_key]:
                i=item["index"];r=m["items"][i];idx=r["row"]+1;im=images[idx]
                require((im["width"],im["height"])==(640,640) and im["file_name"]==f"{idx:06d}.png","Old image identity")
                box=labels.get(idx)
                require((box is not None)==(policy=="old_positive"),"Old box policy")
                self.rows[policy][i]=dict(item,file=self.oldroot/"train2017"/im["file_name"],sha=r["sha256"],box=box)
        for item in self.plan["new_positive"]:
            i=item["index"];r=n["accepted"][i]
            require(r["image_file"]==f"{i:03}.npy" and r["state"]==item["state"],"New image identity")
            x,y,b=origin(r["xyxy"],r["array_sha256"])
            self.rows["new_positive"][i]=dict(item,file=self.newroot/r["image_file"],array_sha=r["array_sha256"],xy=(x,y),box=b)
        for item in self.plan["verified_background"]:
            i=item["index"];r=p["new_patches"][i]
            require(r["group"]==item["group"] and r["patch"]==f"patch-{r['queue_index']:03}.png","Negative identity")
            self.rows["verified_background"][i]=dict(item,file=self.negroot/r["patch"],sha=r["patch_sha256"],box=None)
        self.cache={}
    def get(self,kind,i,cache=False):
        key=(kind,i)
        if key in self.cache:return self.cache[key]
        r=self.rows[kind][i]
        if kind=="new_positive":
            a=np.load(r["file"],allow_pickle=False)
            require(a.shape==(1080,1920,3) and a.dtype==np.uint8 and digest_bytes(a)==r["array_sha"],"New native image changed")
            x,y=r["xy"];a=a[y:y+640,x:x+640].copy()
        else:
            require(file_sha(r["file"])==r["sha"],"Pinned crop changed")
            a=cv2.imread(str(r["file"]),cv2.IMREAD_COLOR)
        require(a is not None and a.shape==(640,640,3) and a.dtype==np.uint8,"Invalid native crop")
        out=(a,pack_boxes([r["box"]] if r["box"] is not None else []),r)
        if cache:self.cache[key]=out
        return out


def make_batch(samples,device):
    images=np.stack([x[0].transpose(2,0,1) for x in samples])
    targets=np.stack([x[1] for x in samples])
    policy=np.array([x[2]["box"] is not None for x in samples],dtype=bool)
    return (torch.from_numpy(images).to(device,dtype=torch.float32),
            torch.from_numpy(targets).to(device),torch.from_numpy(policy).to(device))


def seed_all():
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


def guard():
    free,total=torch.cuda.mem_get_info()
    require(free>=int(1.5*GIB),"GPU free memory below guard")
    require(torch.cuda.max_memory_reserved()<=6*GIB,"GPU reserved cap exceeded")
    return free,total


def init_gpu():
    free,total=guard()
    limit=min(6*GIB,free-int(1.5*GIB))
    require(limit>=2*GIB,"Insufficient safe VRAM")
    torch.cuda.set_per_process_memory_fraction(limit/total)
    torch.cuda.reset_peak_memory_stats()


def step(model,opt,scaler,batch,device):
    x,y,policy=make_batch(batch,device);model.train();opt.zero_grad(set_to_none=True)
    model.head.allowed_policy=policy
    with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=="cuda"):
        result=model(x,y)
    loss=result["total_loss"]
    require(bool(torch.isfinite(loss)),"Nonfinite training loss")
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),10)
    require(bool(torch.isfinite(grad)) and float(grad)>0,"Nonfinite/zero gradient")
    scaler.step(opt);scaler.update()
    if device.type=="cuda":torch.cuda.synchronize();guard()
    return {k:float(v.detach().cpu()) if isinstance(v,torch.Tensor) else float(v) for k,v in result.items()}


def synthetic():
    a=np.zeros((640,640,3),np.uint8)+90;cv2.circle(a,(320,280),15,(0,140,245),-1)
    b=np.zeros_like(a)+100
    c=a.copy();cv2.circle(c,(130,430),10,(0,160,230),-1)
    return [(a,pack_boxes([[305,265,30,30]]),{"box":[305,265,30,30]}),
            (b,pack_boxes([]),{"box":None}),
            (c,pack_boxes([[305,265,30,30],[120,420,20,20]]),{"box":[305,265,30,30]})]


def smoke(base,mode,*,full_positive=False):
    seed_all();device=torch.device(mode)
    if mode=="cuda":init_gpu()
    else:torch.set_num_threads(4)
    run=base/"c2aj/runs/c2aj"
    model=create_model(run/"upstream",run/"yolox_s.pth",full_positive=full_positive).to(device)
    opt=torch.optim.SGD(model.parameters(),lr=0.0005,momentum=.9,weight_decay=5e-4)
    scaler=torch.amp.GradScaler("cuda",init_scale=16.0 if full_positive else 128.0,growth_interval=100000,enabled=mode=="cuda")
    data=synthetic();before=model.head.obj_preds[0].weight.detach().clone()
    # Positive + verified negative, then multi-ball + verified negative.
    ts=[]
    for batch in ([data[0],data[1]],[data[2],data[1]]):
        t=time.monotonic();r=step(model,opt,scaler,batch,device);ts.append(time.monotonic()-t)
        print(json.dumps(dict(mode=mode,seconds=ts[-1],losses=r)),flush=True)
    delta=float((before-model.head.obj_preds[0].weight).abs().max().cpu())
    require(delta>0,"Weights did not update")
    # Exact deterministic eval reload in CPU, using in-memory state.
    model.eval()
    check=torch.zeros((1,3,640,640),device=device)
    with torch.no_grad():
        y=model(check).cpu()
        state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    parameters=sum(p.numel() for p in model.parameters())
    del model,opt,scaler,before
    if mode=="cuda":torch.cuda.empty_cache()
    model2=create_model(run/"upstream",run/"yolox_s.pth",full_positive=full_positive).to(device);model2.load_state_dict(state,strict=True);model2.eval()
    with torch.no_grad():
        z=model2(check).cpu()
        require(torch.equal(y,z),"Non-deterministic reload")
    if mode=="cuda":guard()
    report=dict(mode=mode,seconds=ts,changed_weight_max=delta,parameters=parameters,
                reserved_mib=torch.cuda.max_memory_reserved()/2**20 if mode=="cuda" else 0,shape=list(y.shape),reload_equal=True)
    print(json.dumps(report),flush=True)
    return report


def choose_schedule(dataset,arm,steps):
    fold=dataset.plan["folds"][HELD]
    eligible=fold[f"{arm}_train"]
    rng=random.Random(SEED)
    by={}
    for g in (1,2):
        for state in ("visible","partial","absent"):
            candidates=[]
            for k,indices in eligible.items():
                for i in indices:
                    r=dataset.rows[k][i]
                    if r["group"]==g and r["state"]==state:candidates.append((k,i))
            require(candidates,"Empty group/state stratum")
            by[g,state]=candidates
    # Fixed source-balanced and state-balanced draws, same policy both arms.
    return [[rng.choice(by[1+(step%2),("partial" if (step//2)%2 else "visible")]),
             rng.choice(by[1+(step%2),"absent"])] for step in range(steps)]


def evaluate(model,dataset,device):
    model.eval();fold=dataset.plan["folds"][HELD]["evaluation"]
    counters={str(t):Counter() for t in (.35,.42)}
    start=time.monotonic()
    with torch.no_grad():
        for kind,ids in fold.items():
            for i in ids:
                a,_,r=dataset.get(kind,i)
                x=torch.from_numpy(a.transpose(2,0,1).copy()).to(device,dtype=torch.float32)[None]
                with torch.autocast(device_type="cuda",dtype=torch.float16):raw=model(x)[0].float().cpu().numpy()
                require(raw.shape==(8400,6) and np.isfinite(raw).all(),"Invalid evaluation output")
                xy,wh=raw[:,:2],raw[:,2:4]
                valid=((xy>=0)&(xy<640)&(wh>0)&(wh<=640)).all(1)
                score=np.where(valid,raw[:,4]*raw[:,5],-1)
                j=int(score.argmax());b=r["box"]
                correct=False
                if b is not None:
                    lo=np.clip(xy[j]-wh[j]/2,0,640);hi=np.clip(xy[j]+wh[j]/2,0,640)
                    bl=np.array(b[:2]);bh=bl+np.array(b[2:])
                    inter=np.maximum(np.minimum(hi,bh)-np.maximum(lo,bl),0).prod()
                    correct=inter/max((hi-lo).prod()+b[2]*b[3]-inter,1e-6)>=.5
                for t in (.35,.42):
                    c=counters[str(t)];tag=f"{kind}:{r['state']}"
                    c[tag+":N"]+=1
                    if score[j]>=t:c[tag+(":TP" if correct else ":FP")]+=1
                    if b is not None and not(score[j]>=t and correct):c[tag+":FN"]+=1
                if time.monotonic()-start>180:raise RuntimeError("Evaluation deadline")
    guard()
    return dict(seconds=time.monotonic()-start,counts={k:dict(v) for k,v in counters.items()})


def trial(base,steps,out):
    require(1<=steps<=300,"Update budget")
    require(not out.exists(),"Trial output already exists")
    run=base/"c2aj/runs/c2aj"
    require((run/"smoke-cuda.json").exists(),"CUDA smoke missing")
    smoke_report=json.loads((run/"smoke-cuda.json").read_bytes())
    require(smoke_report["reload_equal"] and smoke_report["reserved_mib"]<=6144,"CUDA smoke gate")
    require(smoke_report["seconds"][0]+(steps-1)*max(1.0,4*smoke_report["seconds"][1])<=540,"Budget exceeds conservative cold plus warm timing bound")
    dataset=Dataset(base);device=torch.device("cuda")
    # Read all selected training patches and preverify before fit; no held frames loaded by optimizer.
    schedules={a:choose_schedule(dataset,a,steps) for a in ("control","treatment")}
    for batches in schedules.values():
        for batch in batches:
            for k,i in batch:dataset.get(k,i,cache=True)
    out.mkdir(parents=True,exist_ok=False)
    report={}
    for arm in ("control","treatment"):
        seed_all();init_gpu();model=create_model(run/"upstream",run/"yolox_s.pth").to(device)
        opt=torch.optim.SGD(model.parameters(),lr=.0005,momentum=.9,weight_decay=5e-4)
        scaler=torch.amp.GradScaler("cuda",init_scale=128.0,growth_interval=100000)
        start=time.monotonic();seen=Counter();last=None
        for j,batch in enumerate(schedules[arm]):
            if time.monotonic()-start>600:raise RuntimeError("Matched arm wall-time cap exceeded")
            samples=[dataset.get(k,i,cache=True) for k,i in batch]
            for k,i in batch:seen[(k,dataset.rows[k][i]["group"],dataset.rows[k][i]["state"])]+=1
            last=step(model,opt,scaler,samples,device)
            if j==0 or (j+1)%50==0:print(json.dumps(dict(arm=arm,step=j+1,loss=last["total_loss"],seconds=time.monotonic()-start)),flush=True)
        elapsed=time.monotonic()-start
        torch.save(model.state_dict(),out/f"{arm}.pt")
        stats=evaluate(model,dataset,device)
        report[arm]=dict(steps=steps,training_seconds=elapsed,loss=last,
                         exposure=[dict(kind=k,group=g,state=s,count=n) for (k,g,s),n in sorted(seen.items())],
                         peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,**stats)
        (out/f"{arm}-report.json").write_text(json.dumps(report[arm],indent=2),encoding="utf8")
        print(json.dumps(report[arm]),flush=True)
        del model,opt,scaler
        torch.cuda.empty_cache()
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("smoke-cpu","smoke-cuda","trial"))
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--steps",type=int)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if args.mode.startswith("smoke"):
        report=smoke(args.base,args.mode.split("-")[1])
        if args.out:
            with args.out.open("x",encoding="utf8") as f:json.dump(report,f,indent=2)
    else:
        require(args.steps is not None and args.out is not None,"Explicit trial budget and output required")
        trial(args.base,args.steps,args.out)


if __name__=="__main__":
    main()
