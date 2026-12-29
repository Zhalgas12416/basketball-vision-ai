import json
from evaluation import c2bc as a


def test_ball_exact_linear_and_bend():
    refs={n:{10:('BALL',[n*30,0,n*30+10,10])} for n in range(1,13)}
    assert a.ball_oracle(refs,3)['hit_rate']==1
    refs[2][10]=('BALL',[60,50,70,60])
    got=a.ball_oracle(refs,3)
    assert got['withheld']==6 and got['hits_16']==5


def test_player_only_bracket_and_conflict():
    t={0:0.,1:.05,2:.1,3:.5,4:.55}
    truth={n:{1:('player',[n*10,0,n*10+10,10])} for n in t}
    matched={0:{1:[0,0,10,10]},1:{},2:{1:[20,0,30,10]},3:{},4:{1:[40,0,50,10]}}
    kept={n:[] for n in t}
    out=json.loads(json.dumps(a.player_oracle(t,truth,matched,kept)))['counts']
    assert out['missed']==2 and out['eligible']==1 and out['span_too_long']==1 and out['hit_no_incumbent_conflict']==1
    kept[1]=[[10,0,20,10]]
    out=json.loads(json.dumps(a.player_oracle(t,truth,matched,kept)))['counts']
    assert out['actual_endpoint_hit']==1 and out['hit_conflict']==1
