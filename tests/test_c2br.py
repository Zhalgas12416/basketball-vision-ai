import numpy as np
from evaluation.c2br import GRID,select,label_group
def test_grid():
    assert GRID==((0,0),(512,0),(640,0),(0,80),(512,80),(640,80))
    raw=np.zeros((8400,6),np.float32);raw[0]=[10,20,8,8,.9,.9]
    assert select([(g,raw) for g in GRID])[:2]==[10.,20.]
def test_visibility():
    b=dict(visibility=0,in_frame=True,visible_pixels=0,uv=[10,10])
    assert label_group(b)=="absent"
    b["visible_pixels"]=1
    assert label_group(b)=="unknown"
    b["visibility"]=1
    assert label_group(b)=="visible"
