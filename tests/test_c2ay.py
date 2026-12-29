import numpy as np
import pytest
from evaluation import c2ay as a

def test_tiles():
    assert len(a.REGIONS)==6 and a.REGIONS[0][0]==0 and a.REGIONS[-1][2]==6242
    assert all(r-l==1280 and t==0 and b==1080 for l,t,r,b in a.REGIONS)
    assert all(x[2]>y[0] for x,y in zip(a.REGIONS,a.REGIONS[1:]))
def test_sample():
    assert len(set(a.IDS))==25 and a.IDS[0]==1 and a.IDS[-1]==901
def test_padding():
    r=np.zeros((1,8400,15),np.float32)
    r[0,0,:5]=[100,530,20,40,1];r[0,0,8]=.9
    r[0,1,:5]=[100,560,20,40,1];r[0,1,8]=.9
    assert a.specialist(r)[0][1]==[180,1020,220,1080] and len(a.specialist(r))==1
def test_reject_csv():
    with pytest.raises(ValueError):a.parse_roles("bad")

