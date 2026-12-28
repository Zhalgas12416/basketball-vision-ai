import pytest
torch=pytest.importorskip("torch")
from evaluation.partial_head_trial import select_examples, optimize, gate


def data():
    raw=torch.zeros(3,3,2,15)
    raw[...,0:4]=torch.tensor([10,10,20,20])
    raw[...,4]=.5
    raw[...,5]=.8
    raw[:,:,0,0:4]=torch.tensor([320,320,20,20])
    boxes=torch.tensor([[310.,310.,20.,20.]]*3)
    feat=torch.zeros(3,2,3,2,192)
    feat[:,1,:,0,0]=1
    feat[:,1,:,1,0]=-1
    return dict(raw=raw,boxes=boxes,features=feat,groups=torch.tensor([0,1,2]),weights=torch.zeros(2,3,193))


def test_hold_source_and_extra_positive_only():
    d=data()
    extra=dict(row=torch.tensor([0,1]),stride=torch.tensor([0,1]),features=torch.ones(2,192))
    x,s,y=select_examples(d,0)
    assert len(y)==12 and int(y.sum())==6
    x2,s2,y2=select_examples(d,0,extra)
    assert len(y2)==13 and y2[-1]==1 and s2[-1]==1
    assert torch.equal(x2[:-1],x)


def test_fixed_optimization_deterministic():
    d=data()
    x,s,y=select_examples(d,0)
    w,losses=optimize(d["weights"][1],x,s,y)
    w2,loss2=optimize(d["weights"][1],x,s,y)
    assert len(losses)==10 and losses[-1]<losses[0]
    assert torch.equal(w,w2) and losses==loss2
    assert torch.equal(d["weights"],torch.zeros_like(d["weights"]))


def m(partial=0,visible=175,fp=45,new=0):
    return dict(partial_tp=partial,visible_tp=visible,fp=fp,new_negative_fp=new)


def test_adoption_gate():
    assert gate(m(),m(0,178,49),m(10,178,45))
    assert not gate(m(),m(0,178,49),m(9,178,45))
    assert not gate(m(),m(0,178,49),m(10,160,45))
    assert not gate(m(),m(0,178,49),m(10,178,100))
    assert not gate(m(),m(0,178,49),m(10,178,45,2))


def test_full_rescore_changes_only_objectness():
    from evaluation.partial_head_trial import rescore
    raw=torch.zeros(8400,15)
    weights=torch.zeros(3,193)
    weights[:,192]=torch.tensor([0.,1.,-1.])
    feat={f"head.obj_preds.{s}.weight":torch.zeros(1,192,n,n) for s,n in enumerate((80,40,20))}
    result=rescore(raw,feat,weights)
    assert torch.equal(result[:,[i for i in range(15) if i!=4]],raw[:,[i for i in range(15) if i!=4]])
    assert torch.allclose(result[:6400,4],torch.full((6400,),.5))
    assert torch.allclose(result[6400:8000,4],torch.sigmoid(torch.ones(1600)))
    assert torch.allclose(result[8000:,4],torch.sigmoid(-torch.ones(400)))
    assert not raw.any()
