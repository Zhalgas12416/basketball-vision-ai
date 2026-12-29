import numpy as np
from evaluation import c2bb as a


def test_weighted_components_threshold_and_position():
    h=np.zeros((288,512),np.float32);h[4,8]=.5
    assert a.components(h)==[]
    h[4,8]=.75;h[4,9]=.75
    assert a.components(h)==[[31.875,15.,1.5]]


def test_box_native_mapping_and_threshold():
    x=np.zeros((8400,6),np.float32);x[0]=[5,6,3,4,.5,.8];x[1]=[640,6,4,3,1,1]
    p=a.box_proposals(x,512,440)
    assert len(p)==1 and p[0][:2]==[517.,446.]


def test_score_distinguishes_missing_wrong_alarm_oracle_unknown():
    labels={(0,i):dict(status=s,center=[10,10] if s in ('visible','partial') else None) for i,s in enumerate(['visible','partial','absent','unknown'])}
    rows=[dict(segment=0,frame=i,winner=w,candidates=c) for i,(w,c) in enumerate([([10,10,1],[[10,10,1]]),([50,50,2],[[50,50,2],[10,10,1]]),([100,100,1],[[100,100,1]]),(None,[])])]
    s=a.score(rows,labels);assert s['counts']['hit']==1 and s['counts']['wrong']==1 and s['counts']['oracle_hit']==2 and s['counts']['absent_alarm']==1
    assert s['positive_hit_rate']==.5 and s['emitted_hit_precision']==1/3 and not s['gate_sample']


def test_prep_rgb_and_order():
    frames=[np.full((1080,1920,3),v,np.uint8) for v in (0,128,255)]
    x=a.prep(frames);assert x.shape==(1,9,288,512) and x.dtype==np.float32
    assert x[0,0,0,0]<x[0,3,0,0]<x[0,6,0,0]
