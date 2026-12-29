import numpy as np
from evaluation import c2be as a


def test_rim_center_and_width_similarity():
    r=a.similarity([10,20,30,30],[100,200,140,220]);m=np.asarray(r).reshape(3,3)
    assert np.allclose(m@[20,25,1],[120,210,1]);assert np.allclose(m@[10,20,1],[100,200,1])


def test_truth_uses_outcome_only_for_matching_actor():
    e=[dict(type='shot',frame=10,player=0,team=0,attrs={'kind':'jump_shot'}),dict(type='made',frame=20,player=1,team=0),dict(type='missed',frame=30,player=0,team=0)]
    r=a.shot_truth(e)[0];assert r['outcome']=='MISSED' and r['end_frame_id']==30


def test_review_matching_and_unknown_actor():
    pred={'shots':[dict(event_id='S0',start_frame_id=2,end_frame_id=4,player_id=None,outcome='UNKNOWN')],'pass_suppressed':0}
    truth=[dict(event_id='R0',start_frame_id=1,end_frame_id=4,player_id='P1',outcome='MADE')]
    obs=[dict(ball=[0,0,1,1]) for _ in range(5)];geom=[dict(rim=[0,0,1,1]) for _ in obs]
    got=a.score(pred,truth,obs,geom);assert got['matched']==1 and got['unknown_actor']==1 and got['unknown_outcome']==1
