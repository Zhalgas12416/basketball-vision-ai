from evaluation.c2bf import close_candidates, overlaps
from evaluation import c2bf as f

RIM=[90,95,110,105]
def row(n,x,y,state="IN_FLIGHT"):
    return dict(frame_id=n,timestamp_s=n/30,ball_u=x,ball_v=y,state=state,
                controller="P0" if state=="PLAYER_CONTROL" else None,controller_team="A",shot=0)

def test_direct_and_review_only():
    rows=[row(0,100,90,"PLAYER_CONTROL"),row(1,100,101)]
    e,=close_candidates(rows,RIM)
    assert e["outcome"]=="UNKNOWN" and e["points"] is None and e["status"]=="REVIEW"
    assert e["player_id"]=="P0" and e["end_frame_id"]==1

def test_near_then_descent():
    rows=[row(0,120,95,"PLAYER_CONTROL"),row(1,120,102),row(2,120,106)]
    assert len(list(close_candidates(rows,RIM)))==1

def test_no_gap_or_static_or_far_release():
    start=row(0,100,90,"PLAYER_CONTROL")
    for rows in ([start,row(2,100,106)], [start,row(1,100,95),row(2,100,95)],
                 [row(0,20,90,"PLAYER_CONTROL"),row(1,100,105)],
                 [start,row(1,None,None,"MISSING"),row(2,100,110)]):
        assert not list(close_candidates(rows,RIM))

def test_no_overlap(monkeypatch):
    rows=[row(0,100,90,"PLAYER_CONTROL"),row(1,100,101)]
    original=dict(start_frame_id=0,end_frame_id=1,event_id="S0",outcome="MADE",points=None)
    base=dict(shots=[original],pass_candidates=0,pass_suppressed=0)
    monkeypatch.setattr(f,"rim_segments",lambda *args:[(rows,RIM)])
    monkeypatch.setattr(f,"recognize_events",lambda *args:[])
    assert f.augment(rows,[],{},base)==base
    assert base["shots"]==[original]
    monkeypatch.setattr(f,"recognize_events",lambda *args:[dict(original,event_type="PASS")])
    assert f.augment(rows,[],{},dict(base,shots=[]))["shots"]==[]
    monkeypatch.setattr(f,"recognize_events",lambda *args:[])
    trial=f.augment(rows,[],{},dict(base,shots=[]))
    assert len(trial["shots"])==1 and trial["shots"][0]["event_id"]=="C0"
