from evaluation.c2bq import contains, veto, winner, candidates
import numpy as np

def test_role_veto_only_without_active_overlap():
    ball=[4,4,6,6]; inactive=[[0,0,10,10]]
    assert contains(inactive[0],ball)
    assert veto(ball,inactive,[])
    assert not veto(ball,inactive,[[3,3,9,9]])
    assert not veto([20,20,22,22],inactive,[])

def test_fixed_rank_and_abstention():
    rows=[([0,0,2,2],.2),([2,2,4,4],.4),([4,4,6,6],.4)]
    assert winner(rows)==rows[1] and winner([]) is None

def test_class_specific_threshold():
    arr=np.zeros((6,8400,15),np.float32)
    a=arr[0];a[0,:4]=[300,300,10,10];a[0,4]=.5;a[0,5]=.4;a[0,8]=.9
    a[1,:4]=[350,300,10,10];a[1,4]=.5;a[1,5]=.2
    z=candidates(arr)
    assert len(z)==1 and abs(z[0][1]-.2)<1e-6
