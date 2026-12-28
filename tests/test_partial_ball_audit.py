import numpy as np
import pytest
from evaluation.partial_ball_audit import first_failure, audit


BOX=np.array([310,310,20,20],np.float32)


def proposal(x=320,obj=.8,ball=.8,other=0):
    r=np.zeros(15,np.float32);r[:7]=[x,320,20,20,obj,ball,other];return r


@pytest.mark.parametrize("rows,result",[
    ([proposal(x=60)],"geometry"),
    ([proposal(obj=.01)],"objectness"),
    ([proposal(ball=.1)],"ball_factor"),
    ([proposal(other=.9)],"class_gate"),
    ([proposal(obj=.5),proposal(x=60,obj=.95,ball=.95)],"ranking"),
    ([proposal()],"hit"),
])
def test_disjoint_first_failure(rows,result):
    assert first_failure(np.stack(rows),BOX,.35)[0]==result


def test_objectness_survives_geometry_for_partial():
    raw=np.stack([proposal(obj=.001),proposal(x=50)])
    reason,has_pred,best_obj=first_failure(raw,BOX,.05)
    assert reason=="objectness" and has_pred and best_obj==pytest.approx(.001)


def test_aggregate_keeps_absent_separate_and_subgroups():
    raw=np.stack([np.stack([proposal()]),np.stack([proposal(obj=.001)]),np.stack([proposal()])])
    boxes=np.stack([BOX,BOX,np.zeros(4,np.float32)])
    p=audit(raw,boxes,["visible","partial","absent"],[0,1,1])
    assert p["0.35"]["losses"]["visible"]=={"hit":1}
    assert p["0.35"]["losses"]["partial"]=={"objectness":1}
    assert p["0.35"]["totals"]=={"tp":1,"fp":1,"fn":1}


def test_training_eligibility_counts():
    from evaluation.partial_ball_audit import training_eligibility
    good=proposal().reshape(1,1,15)
    bad=proposal(x=60).reshape(1,1,15)
    raw=np.stack([good,bad,good])
    boxes=np.stack([BOX,BOX,BOX])
    result=training_eligibility(raw,boxes,["partial","partial","visible"],[0,1,2])
    assert result["all:partial"]=={"examples":2,"with_positive":1,"positive_anchors":1,"negative_anchors":1}
    assert result["all:visible"]["positive_anchors"]==1
