import numpy as np
from evaluation.c2bl import court_ok, rescue, low_rows, POLY

def test_inside_outside_and_margin():
    assert court_ok([3100,400,3200,500])
    assert not court_ok([100,10,150,60])
    assert court_ok([3100,920,3200,1000])

def test_rescue_preserves_incumbent_and_rejects_duplicates():
    old=[([3100,400,3200,500],.8),([100,10,150,60],.8)]
    low=[([3102,402,3202,502],.4),([3300,400,3400,500],.3),([20,10,70,60],.4)]
    boxes,gate,kept=rescue(old,low)
    assert gate==[0] and kept==[0,2]
    assert boxes[:2]==old and boxes[2][0]==low[1][0]

def test_raw_top100_and_class_winner():
    from evaluation import c2ay as ay
    arr=np.zeros((6,8400,15),np.float32)
    a=arr[0]
    a[0,:4]=[300,300,20,40];a[0,4]=.5;a[0,8]=.7
    a[1,:4]=[300,300,20,40];a[1,4]=.8;a[1,8]=.8 # high score not recovery
    a[2,:4]=[300,300,20,40];a[2,4]=.9;a[2,5]=.9;a[2,8]=.8 # ball winner
    result=low_rows(arr)
    assert len(result)==1 and abs(result[0][1]-.35)<1e-6
