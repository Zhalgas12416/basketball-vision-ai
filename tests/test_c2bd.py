from adapters.base_tracker import Observation
from evaluation import c2bd as a


def test_wrist_gating_and_official_veto():
    ball=Observation('x',0,0,'basketball',(95,95,105,105),'synthetic')
    player=Observation('x',0,0,'player',(10,0,110,140),'synthetic',temp_track_id='P0')
    assert a.wrist_evidence([player],ball,(),{})==('FREE',None)
    assert a.wrist_evidence([player],ball,(),{(0,'P0'):[[100,100]]})==('NEAR','P0')
    ref=Observation('x',0,0,'referee',(80,64,120,164),'synthetic',temp_track_id='P10')
    assert a.wrist_evidence([player,ref],ball,(),{(0,'P0'):[[100,100]]})==('EXCLUDED',None)


def test_pass_actual_catch_not_intended():
    def ev(k,n,p,o):return dict(type=k,frame=n,player=p,other=o,team=0)
    refs,_=a.references([ev('pass',1,0,1),ev('catch',4,1,0),ev('pass',10,1,2)])
    assert refs==[dict(frame=4,sender='P0',recipient='P1',handoff=False)]


def test_metrics_visibility_and_false_control():
    p=[dict(frame_id=n,controller=got) for n,got in enumerate(('P0','P2','P1',None))]
    g=[dict(frame=n,owner=want,state='held',ball_visible=v,owner_visible=True) for n,(want,v) in enumerate((('P0',True),('P1',True),(None,True),('P3',False)))]
    c,_=a.possession_score(p,g);m=a.metrics(c)
    assert m['supported_recall']==.5 and m['emitted_precision']==1/3 and m['false_control_rate']==1 and m['owner_recall']==1/3
