import numpy as np
import pytest
from evaluation import c2av as a

def test_sample():
    assert len(set(a.IDS))==100 and a.IDS[0]==1 and a.IDS[-1]==900

def test_gate_distance():
    h=np.eye(3)
    assert a.gate(h,[1,1,3,4])
    assert a.gate(h,[27,14,29,15.5])
    assert not a.gate(h,[28,14,29,15.5])
    assert a.gate(-h,[1,1,3,4]) is None

def test_manual_homography():
    assert all(a.gate(a.homography(),[x-1,y-2,x+1,y]) for x,y in a.CORNERS)

def test_rescue_preserves_high_and_excludes_outside():
    h=np.eye(3); high=[[[1,1,3,4],.8]]
    low=[[[1,1,3,4],.4],[[6,1,8,4],.3],[[30,5,32,8],.4]]
    boxes,old,kept,s=a.extend(h,high,low)
    assert old==[0] and kept==[0,1] and boxes[1]==low[1]
    assert s=={"low_candidates":3,"overlap_rejected":1,"court_rejected":1,"added":1}

def test_reject_bad_role_schema():
    with pytest.raises(ValueError):a.truth("wrong","wrong")

