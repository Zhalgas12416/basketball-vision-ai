import numpy as np
import pytest
from evaluation import c2ax as a

def candidate(raw,i,c,xywh,score):
    raw[0,i,:4]=xywh;raw[0,i,4]=1;raw[0,i,5+c]=score

def test_class_mapping_and_box_transform():
    r=np.zeros((1,8400,15),np.float32)
    candidate(r,0,8,[100,100,20,40],.95) # referee must never be player
    candidate(r,1,3,[200,200,20,40],.9)
    candidate(r,2,5,[200,200,20,40],.8) # merged action duplicate
    candidate(r,3,0,[300,300,10,10],.7)
    candidate(r,4,1,[350,350,10,10],.9) # distinct ball-in-basket excluded
    got=a.decode(r)
    assert [(x,y) for x,y,s in got]==[("player",[380,360,420,440]),("basketball",[590,590,610,610])]
def test_threshold_and_shape():
    r=np.zeros((1,8400,15),np.float32)
    candidate(r,0,7,[100,100,20,40],.49)
    candidate(r,1,0,[200,200,20,20],.34)
    assert not a.decode(r)
    with pytest.raises(ValueError):a.decode(r[:,:4])
def test_sample():
    assert len(set(a.IDS))==25 and a.IDS[0]==1 and a.IDS[-1]==900

