"""Opt-in three-fold objectness-head trial; no production or default changes.

Plan and test code are CPU-safe. Actual extraction/replay require local CUDA;
fitting requires an explicit approved-fit argument. Never use label-derived
indices in the model's inference path.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from evaluation.hard_negative_queue import file_sha


def select_examples(data,held,extra=None):
    import torch
    raw,boxes=data["raw"],data["boxes"]
    xy,wh=raw[...,:2],raw[...,2:4]
    valid=((xy>=0)&(xy<640)&(wh>0)&(wh<=640)).all(-1)
    lo=(xy-wh/2).clamp(0,640);hi=(xy+wh/2).clamp(0,640)
    gt=boxes[:,None,None,:2];size=boxes[:,None,None,2:]
    inter=(torch.minimum(hi,gt+size)-torch.maximum(lo,gt)).clamp_min(0).prod(-1)
    iou=inter/((hi-lo).prod(-1)+size.prod(-1)-inter).clamp_min(1e-6)
    pos=iou>=.5;neg=(iou<.2)&(raw[...,5]>=.25)&(raw[...,4]>=.01)
    keep=(data["groups"]!=held)[:,None,None]&valid&(pos|neg)
    n,s,k=keep.nonzero(as_tuple=True)
    x=data["features"][n,1,s,k];y=pos[n,s,k].float()
    if extra is not None:
        eligible=data["groups"][extra["row"]]!=held
        x=torch.cat([x,extra["features"][eligible]])
        s=torch.cat([s,extra["stride"][eligible]])
        y=torch.cat([y,torch.ones(int(eligible.sum()),dtype=y.dtype)])
    if not y.any() or y.all():raise ValueError("Need both positive and negative examples")
    return x,s,y


def optimize(initial,x,s,y):
    import torch
    from torch.nn import functional as F
    w=initial.clone().requires_grad_()
    opt=torch.optim.Adam([w],lr=.001)
    losses=[]
    for _ in range(10):
        logits=(x*w[s,:192]).sum(-1)+w[s,192]
        loss=F.binary_cross_entropy_with_logits(logits,y)
        opt.zero_grad();loss.backward()
        if not torch.isfinite(w.grad).all():raise ValueError("Nonfinite gradient")
        opt.step();losses.append(float(loss.detach()))
    return w.detach(),losses


def gate(original,control,treatment):
    def precision(m):
        tp=m["partial_tp"]+m["visible_tp"]
        return tp/max(1,tp+m["fp"])
    return (treatment["partial_tp"]>=10
            and treatment["visible_tp"]>=max(original["visible_tp"],control["visible_tp"])-.02*580
            and precision(treatment)>=max(precision(original),precision(control))
            and treatment["new_negative_fp"]<=min(original["new_negative_fp"],control["new_negative_fp"])+1)


def read(path):return json.loads(path.read_text(encoding="utf-8-sig"))


def require(ok,why):
    if not ok:raise ValueError(why)


def inputs(a):
    import torch
    require(file_sha(a.plan)==a.plan_sha256,"Anchor-plan pin mismatch")
    p=read(a.plan)
    require(p["status"]=="PLAN_ONLY" and p["total_added_anchors"]==79 and len(p["added"])==26,
            "Wrong preregistered plan")
    pins=p["pins"]
    for n in ("manifest","baseline","features"):
        require(file_sha(getattr(a,n))==pins[n],"Input pin mismatch "+n)
    m=read(a.manifest)
    full=torch.load(a.baseline,map_location="cpu",weights_only=True)
    old=torch.load(a.features,map_location="cpu",weights_only=True)
    require(all(d["pin"]==pins["manifest"] and d["model"]==pins["model"] for d in (full,old)),
            "Model/manifest mismatch")
    require(torch.equal(full["boxes"],old["boxes"]) and torch.equal(full["groups"],old["groups"]),"Cache mismatch")
    groups=[m["split_plan"]["development"].index(r["source"]) for r in m["items"]]
    require(groups==old["groups"].tolist() and len(groups)==630,"Manifest order mismatch")
    for r in p["added"]:
        require(groups[r["row"]]==r["group"] and m["items"][r["row"]]["state"]=="partial",
                "Planned row is not approved partial training input")
    return p,m,full,old


def load_coco(dataset,m):
    p=dataset/"annotations"/"instances_train2017.json"
    require(file_sha(p)==m["coco_sha256"],"COCO pin mismatch")
    return read(p)


def image_at(dataset,m,coco,i):
    import cv2
    r=m["items"][i];image=coco["images"][i]
    name=image["file_name"]
    require(image["id"]==r["row"]+1 and Path(name).name==name,"Image row/path mismatch")
    path=dataset/"train2017"/name
    require(file_sha(path)==r["sha256"],"Native crop digest mismatch")
    im=cv2.imread(str(path),cv2.IMREAD_COLOR)
    require(im is not None and im.shape==(640,640,3),"Invalid native crop")
    return im


def load_probe(path,expected):
    import torch
    from evaluation.box_graph import Probe,model
    require(file_sha(path)==expected==model.SHA256,"Model pin mismatch")
    require(torch.cuda.is_available(),"CUDA unavailable")
    require(torch.cuda.mem_get_info()[0]>=2*2**30,"Insufficient free VRAM for single sequential job")
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.8)
    torch.cuda.reset_peak_memory_stats()
    model.MODEL=path  # isolated evaluation process only, no repository edits
    return Probe().cuda().eval(),model


def infer_probe(net,im):
    import cv2,torch
    feats={}
    raw=net(torch.from_numpy(cv2.dnn.blobFromImage(im)).cuda(),features=feats)[0]
    require(tuple(raw.shape)==(8400,15) and torch.isfinite(raw).all(),"Invalid model output")
    return raw,feats


def check_raw(actual,expected):
    import torch
    # Different native GPU kernels can differ slightly in coordinates but
    # probabilities must reproduce tightly. Baseline counts are checked again.
    torch.testing.assert_close(actual[:,:4].cpu(),expected[:,:4],atol=.02,rtol=1e-4)
    torch.testing.assert_close(actual[:,4:].cpu(),expected[:,4:],atol=2e-5,rtol=1e-4)


def local_stride(anchor):
    if 0<=anchor<6400:return 0,anchor
    if 6400<=anchor<8000:return 1,anchor-6400
    if 8000<=anchor<8400:return 2,anchor-8000
    raise ValueError("Invalid raw anchor index")


def extract(a):
    import torch
    p,m,full,old=inputs(a);coco=load_coco(a.dataset,m)
    require(not a.out.exists(),"Output exists")
    t=perf_counter();net,_=load_probe(a.model,p["pins"]["model"])
    records=[]
    with torch.inference_mode():
        for r in p["added"]:
            i=r["row"];raw,features=infer_probe(net,image_at(a.dataset,m,coco,i))
            check_raw(raw,full["raw"][i])
            for j in r["anchors"]:
                stride,k=local_stride(j)
                x=features[f"head.obj_preds.{stride}.weight"][0].flatten(1).T[k].cpu()
                w=old["weights"][1,stride]
                torch.testing.assert_close(((x*w[:192]).sum()+w[192]).sigmoid(),
                                           full["raw"][i,j,4],atol=2e-5,rtol=1e-4)
                records.append((i,j,stride,x))
            if perf_counter()-t>120:raise TimeoutError("Supplementary extraction deadline")
    rows,anchors,strides,features=zip(*records,strict=True)
    result=dict(plan_sha256=a.plan_sha256,row=torch.tensor(rows),anchor=torch.tensor(anchors),
                stride=torch.tensor(strides),features=torch.stack(features),
                elapsed_seconds=perf_counter()-t,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    with a.out.open("xb") as f:torch.save(result,f)
    print(json.dumps(dict(features=len(rows),sha256=file_sha(a.out),seconds=result["elapsed_seconds"],
                          peak_reserved_mib=result["peak_reserved_mib"])))


def fit(a):
    import torch
    require(a.approved_fit,"Explicit fit approval argument required")
    require(not a.out.exists(),"Output exists")
    p,_,_,old=inputs(a)
    require(file_sha(a.supplement)==a.supplement_sha256,"Supplement pin mismatch")
    e=torch.load(a.supplement,map_location="cpu",weights_only=True)
    expected=[(r["row"],j) for r in p["added"] for j in r["anchors"]]
    require(e["plan_sha256"]==a.plan_sha256 and list(zip(e["row"].tolist(),e["anchor"].tolist(),strict=True))==expected
            and e["stride"].tolist()==[local_stride(j)[0] for _,j in expected]
            and e["features"].shape==(79,192) and torch.isfinite(e["features"]).all(),"Supplement identity mismatch")
    torch.set_num_threads(4);torch.manual_seed(0)
    weights={};metrics={}
    for g in range(3):
        wg={};mg={}
        for mode in ("control","treatment"):
            x,s,y=select_examples(old,g,e if mode=="treatment" else None)
            t=perf_counter()
            w,losses=optimize(old["weights"][1],x,s,y)
            wg[mode]=w;mg[mode]=dict(positives=int(y.sum()),negatives=int(len(y)-y.sum()),
                                    losses=losses,seconds=perf_counter()-t)
        weights[str(g)]=wg;metrics[str(g)]=mg
    with a.out.open("xb") as f:
        torch.save(dict(plan_sha256=a.plan_sha256,supplement_sha256=a.supplement_sha256,
                        weights=weights,metrics=metrics),f)
    print(json.dumps(dict(weights_sha256=file_sha(a.out),folds=metrics)))


def score(raw,model,box,t):
    hit=model.decode(raw,(0,0,640,640),(640,640),t)
    if hit is None:return "none"
    if box[2]<=0:return "fp"
    a,b,c,d=hit[0];x,y,w,h=box
    inter=max(0,min(c,x+w)-max(a,x))*max(0,min(d,y+h)-max(b,y))
    return "tp" if inter/((c-a)*(d-b)+w*h-inter)>=.5 else "fp"


def rescore(raw,features,w):
    import torch
    from torch.nn import functional as F
    values=[]
    for stride,weight in enumerate(w):
        x=features[f"head.obj_preds.{stride}.weight"]
        values.append(F.conv2d(x,weight[:192].reshape(1,192,1,1),weight[192:]).flatten())
    pred=raw.clone()
    pred[:,4]=torch.cat(values).sigmoid()
    return pred


def replay(a):
    import torch
    import numpy as np
    from evaluation.hard_negative_studio import ReviewStore
    p,m,full,_=inputs(a);coco=load_coco(a.dataset,m)
    require(file_sha(a.heads)==a.heads_sha256,"Heads pin mismatch")
    h=torch.load(a.heads,map_location="cpu",weights_only=True)
    require(h["plan_sha256"]==a.plan_sha256,"Heads plan mismatch")
    require(file_sha(a.negative_plan)==a.negative_plan_sha256,"Negative-plan pin mismatch")
    n=read(a.negative_plan)
    s=ReviewStore(a.queue_dir,n["queue_sha256"],n["inputs"]["receipt_sha256"])
    require(s.final and file_sha(s.final_path)==n["inputs"]["review_sha256"],"Review mismatch")
    require([r["queue_index"] for r in n["new_patches"]]==[i for i in range(len(s.names)) if s.decisions[str(i)]=="verified_absent"],
            "Negative plan mismatch")
    require(not a.out.exists(),"Output exists")
    net,model=load_probe(a.model,p["pins"]["model"])
    heads={g:{mode:w.cuda() for mode,w in h["weights"][str(g)].items()} for g in range(3)}
    tally=Counter();t=perf_counter()
    def evaluate(im,g,state,box,expected=None):
        raw,features=infer_probe(net,im)
        if expected is not None:check_raw(raw,expected)
        preds={"original":raw[None].cpu().numpy()}
        for mode,w in heads[g].items():preds[mode]=rescore(raw,features,w)[None].cpu().numpy()
        for mode,arr in preds.items():
            for th in (.35,.05):
                status=score(arr,model,box,th);tally[(g,state,mode,str(th),status)]+=1
        if perf_counter()-t>240:raise TimeoutError("Full replay deadline")
    with torch.inference_mode():
        for i,item in enumerate(m["items"]):
            evaluate(image_at(a.dataset,m,coco,i),int(full["groups"][i]),item["state"],full["boxes"][i].tolist(),full["raw"][i])
        import cv2
        for r in n["new_patches"]:
            path=a.queue_dir/r["patch"]
            require(path.name==s.names[r["queue_index"]] and file_sha(path)==r["patch_sha256"],"Negative patch mismatch")
            im=cv2.imread(str(path),cv2.IMREAD_COLOR)
            require(im is not None and im.shape==(640,640,3),"Invalid negative patch")
            evaluate(im,r["group"],"new_negative",[0,0,0,0])
    def stats(mode,threshold):
        f=lambda states,status:sum(v for (g,s,m,t,x),v in tally.items() if s in states and m==mode and t==threshold and x==status)
        return dict(partial_tp=f(["partial"],"tp"),visible_tp=f(["visible"],"tp"),
                    fp=f(["partial","visible","absent","new_negative"],"fp"),
                    new_negative_fp=f(["new_negative"],"fp"))
    scores={mode:{str(th):stats(mode,str(th)) for th in (.35,.05)} for mode in ("original","control","treatment")}
    for mode,th,tp,fp in (("original","0.35",174,45),("original","0.05",240,110),
                          ("control","0.35",178,49),("control","0.05",246,117)):
        q=scores[mode][th]
        require(q["visible_tp"]==tp and q["partial_tp"]==0 and q["fp"]-q["new_negative_fp"]==fp,
                "Pinned original/control replay drift: "+mode+" "+th)
    result=dict(plan_sha256=a.plan_sha256,heads_sha256=a.heads_sha256,negative_plan_sha256=a.negative_plan_sha256,
                scores=scores,gate=gate(*(scores[m]["0.35"] for m in ("original","control","treatment"))),
                per_source=[dict(group=g,state=s,mode=m,threshold=th,status=x,count=v) for (g,s,m,th,x),v in tally.items()],
                elapsed_seconds=perf_counter()-t,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    with a.out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k!="per_source"}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    for mode in ("extract","fit","replay"):
        q=sub.add_parser(mode)
        for n in ("plan","manifest","baseline","features","out"):q.add_argument("--"+n,type=Path,required=True)
        q.add_argument("--plan-sha256",required=True)
        if mode!="fit":
            for n in ("dataset","model"):q.add_argument("--"+n,type=Path,required=True)
        if mode=="fit":
            q.add_argument("--supplement",type=Path,required=True);q.add_argument("--supplement-sha256",required=True)
            q.add_argument("--approved-fit",action="store_true")
        if mode=="replay":
            for n in ("heads","negative-plan","queue-dir"):q.add_argument("--"+n,type=Path,required=True)
            q.add_argument("--heads-sha256",required=True);q.add_argument("--negative-plan-sha256",required=True)
    a=p.parse_args();{"extract":extract,"fit":fit,"replay":replay}[a.mode](a)


if __name__=="__main__":main()
