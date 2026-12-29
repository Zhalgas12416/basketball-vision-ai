import numpy as np
from evaluation.c2bk import tile_proposals, agreement, near_ball, seam_merge

def blank():
    return np.zeros((300,80),np.float32),np.zeros((300,4),np.float32)

def test_native_geometry_and_padding():
    p,b=blank()
    p[0,0]=.8; b[0]=[.5,.25,.25,.25]
    p[1,0]=.9; b[1]=[.5,.95,.2,.1]
    z=tile_proposals(p,b)
    assert len(z)==1 and z[0][0]=="player"
    assert z[0][1]==[480.,160.,800.,480.]

def test_winner_and_threshold():
    p,b=blank();b[:3]=[.5,.5,.1,.1]
    p[0,0]=.49; p[1,0]=.6;p[1,5]=.8;p[2,32]=.4
    z=tile_proposals(p,b)
    assert len(z)==1 and z[0][0]=="basketball"

def test_confirmation_keeps_detector_coordinates_and_no_hallucinations():
    detections=[([1.,1.,11.,11.],.8),([40.,40.,50.,50.],.7)]
    assert agreement(detections,np.array([[2,2,12,12]]))==detections[:1]
    assert agreement(detections,np.empty((0,4)))==[]

def test_ball_distance_inclusive_and_seam():
    assert near_ball([0,0,2,2],np.array([[16,0,18,2]]))
    assert not near_ball([0,0,2,2],np.array([[17,0,19,2]]))
    from evaluation import c2ay as a
    boxes=[[] for _ in a.REGIONS]
    boxes[1]=[["basketball",[0,0,5,5],.9],["basketball",[10,10,20,20],.8]]
    assert len(seam_merge(boxes))==1
