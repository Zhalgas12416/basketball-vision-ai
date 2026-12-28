import numpy as np
import pytest
from evaluation.partial_anchor_plan import plan_anchors


def sample():
    sizes=(4,3,2); raw=np.zeros((3,9,15),np.float32)
    raw[:,:,0:4]=[50,50,20,20]
    raw[:,:,4]=.5
    raw[:,:,5]=.9
    raw[:,1,:5]=[320,320,20,20,.01]  # correct but top-objectness censored
    raw[1,0,:5]=[320,320,20,20,.9]  # already retained
    raw[2,1,:5]=[50,50,20,20,.01]   # visible case, not selected
    boxes=np.tile(np.array([310,310,20,20],np.float32),(3,1))
    indices=np.stack([np.argmax(raw[:,0:4,4],1),np.argmax(raw[:,4:7,4],1)+4,
                      np.argmax(raw[:,7:9,4],1)+7],axis=1)
    sparse=raw[np.arange(3)[:,None],indices][:,:,None,:]
    return raw,sparse,boxes,["partial","partial","visible"],[0,1,2],sizes


def test_add_only_censored_partial_and_no_held_source():
    *args,sizes=sample()
    p=plan_anchors(*args,strides=sizes,top_k=1,cap=1)
    assert len(p["added"])==1
    assert p["added"][0]["row"]==0
    assert p["added"][0]["anchors"]==[1]
    assert p["folds"][0]["added_train_rows"]==[]
    assert p["folds"][1]["added_train_rows"]==[0]
    assert p["folds"][2]["added_train_rows"]==[0]


def test_sparse_parity_failure():
    *args,sizes=sample(); args[1]=args[1].copy();args[1][0,0,0,4]=.3
    with pytest.raises(ValueError,match="parity"):
        plan_anchors(*args,strides=sizes,top_k=1,cap=1)


def test_cap_and_iou_tie_order():
    *args,sizes=sample()
    raw,sparse,boxes,states,groups=args
    raw[0,2,:5]=[320,320,20,20,.02]
    raw[0,3,:5]=[320,320,20,20,.03]
    p=plan_anchors(*args,strides=sizes,top_k=1,cap=2)
    assert p["added"][0]["anchors"]==[1,2]
