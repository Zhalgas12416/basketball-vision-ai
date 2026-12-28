"""C.2AM one approved intermediate background weight, no sweep."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import torch
from evaluation.complete_background_trial import verified
from evaluation.trainable_ball_trial import create_model,seed_all,init_gpu,step,evaluate,require,obj_terms
from evaluation.hard_negative_queue import file_sha
WEIGHT=.25
SCHEDULE="93612bd4653f4d761535ac16623797afcd0d80c118a43852cc82a4d284a5091d"

def run(base,out):
    require(not out.exists(),"Existing trial")
    # Both endpoint synthetic CUDA gates have already passed. Verify the
    # interpolated per-anchor gradient contract before the approved fit.
    z=torch.zeros(2,4,requires_grad=True)
    t=torch.tensor([[1.,0.,1.,0.],[0.,0.,0.,0.]])
    p=torch.tensor([True,False])
    grads=[]
    for w in (0.,1.,WEIGHT):
        z.grad=None;obj_terms(z,t,p,full_positive=w).sum().backward()
        grads.append(z.grad.clone())
    require(torch.equal(grads[2],grads[0]+WEIGHT*(grads[1]-grads[0])),"Intermediate gradient mismatch")
    d,s=verified(base,300)
    parent=base/"c2al/runs/c2al/trial/schedule.json"
    require(file_sha(parent)==SCHEDULE and json.loads(parent.read_bytes())==json.loads(json.dumps(s)),"Matched schedule changed")
    out.mkdir(parents=True,exist_ok=False)
    seed_all();init_gpu();dev=torch.device("cuda");root=base/"c2aj/runs/c2aj"
    model=create_model(root/"upstream",root/"yolox_s.pth",full_positive=WEIGHT).to(dev)
    opt=torch.optim.SGD(model.parameters(),lr=.0005,momentum=.9,weight_decay=5e-4)
    scaler=torch.amp.GradScaler("cuda",init_scale=16.,growth_interval=100000)
    start=time.monotonic()
    for i,b in enumerate(s):
        require(time.monotonic()-start<600,"Time cap exceeded")
        last=step(model,opt,scaler,[d.get(k,n,cache=True) for k,n in b],dev)
        if i==0 or (i+1)%50==0:print(json.dumps(dict(step=i+1,loss=last["total_loss"],seconds=time.monotonic()-start)),flush=True)
    elapsed=time.monotonic()-start
    torch.save(model.state_dict(),out/"quarter.pt")
    result=dict(weight=WEIGHT,steps=300,training_seconds=elapsed,loss=last,schedule_sha256=SCHEDULE,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,**evaluate(model,d,dev))
    (out/"report.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result),flush=True)
    del model,opt,scaler;torch.cuda.empty_cache()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.base,a.out)
