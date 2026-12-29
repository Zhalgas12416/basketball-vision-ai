from evaluation.c2bg import speed, motion_evidence
from adapters.base_tracker import Observation

def frame(n, x, px=0, shot=0, ball=True):
    return dict(frame=n,time=n/30,shot=shot,ball=[x,30,x+2,32] if ball else None,
                people=[dict(id="P0",role="player",team="A",box=[px,0,px+30,100],wrists=[[x+1,31]])])

def test_translation_cancels_motion():
    assert speed(frame(0,10),frame(1,30,20),"P0") < 1e-8

def test_fast_relative_motion():
    assert speed(frame(0,10),frame(1,30),"P0") > .16

def test_missing_gaps_and_cut_are_unknown():
    a=frame(0,10)
    for b in (frame(2,30),frame(1,30,shot=1),frame(1,30,ball=False)):
        assert speed(a,b,"P0") is None

def test_veto_only_supported_fast_motion(monkeypatch):
    import evaluation.c2bg as f
    monkeypatch.setattr(f.d,"wrist_evidence",lambda *args:("NEAR","P0"))
    ball=Observation("t",1,1/30,"basketball",(30,30,32,32),"synthetic")
    a,b=frame(0,10),frame(1,30)
    assert motion_evidence([],ball,(),{}, {0:a,1:b}) == ("FREE",None)
    assert motion_evidence([],ball,(),{}, {1:b}) == ("NEAR","P0")
