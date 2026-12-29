import numpy as np
from evaluation import c2au as a

def test_preserves_incumbent_and_rejects_duplicate():
    old=[[[1,1,3,3],.7],[[20,1,22,3],.8]]
    low=[[[1,1,3,3],.4],[[5,1,7,3],.3],[[21,1,22,3],.26],[[4,1,5,3],.8]]
    combined, incumbent, kept, stats=a.rescue(np.eye(3),old,low)
    assert incumbent==[0] and kept==[0,2]
    assert combined[:2]==old and stats["added"]==1 and stats["ignored_high"]==1
    assert stats["overlap_rejected"]==1 and stats["court_rejected"]==1

def test_invalid_new_rejected_and_invalid_baseline_kept():
    old=[[[1,1,3,3],.7]]
    c,b,k,s=a.rescue(np.zeros((3,3)),old,[[[4,1,5,3],.4]])
    assert b==k==[0] and s["court_rejected"]==1

def test_threshold_and_euclidean_boundary():
    c,b,k,s=a.rescue(np.eye(3),[],[[[9.4,1,10.6,2],.25],[[9.6,3,10.6,4],.3]])
    assert len(k)==1 and s["added"]==1 and s["court_rejected"]==1

def test_pairing_remains_one_to_one():
    truth={1:("player",(1,1,3,3)),2:("player",(5,1,7,3))}
    old=[[[1,1,3,3],.7]]
    combined,b,k,s=a.rescue(np.eye(3),old,[[[5,1,7,3],.3]])
    before,bl=a.assess(truth,combined,b); after,al=a.assess(truth,combined,k)
    assert before["tp"]==1 and after["tp"]==2 and bl[1]==al[1]
