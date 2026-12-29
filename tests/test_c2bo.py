from evaluation.c2bo import MIDPOINTS, prepare, policy
from evaluation import c2ay as ay
import numpy as np

def test_temporal_selection():
    assert len(MIDPOINTS)==24 and not set(MIDPOINTS)&set(ay.IDS)
    assert all(a<n<b for a,n,b in zip(ay.IDS,MIDPOINTS,ay.IDS[1:]))

def test_preprocessor_exact():
    rgb=np.zeros((1080,1280,3),np.uint8);rgb[:,:,0]=123
    out=prepare(rgb)
    assert out.shape==(640,640,3) and (out[:540,:,2]==123).all()
    assert (out[540:]==114).all()

def test_target_never_used_as_context(monkeypatch):
    from evaluation import c2bo as t
    context=[{"n":1,"boxes":[],"gate":[]}]
    monkeypatch.setattr(t.bn,"reject",lambda target,j,ctx: ctx==context and target["n"]==2)
    monkeypatch.setattr(t.bl,"court_ok",lambda _:True)
    row=policy(2,[([100,100,120,160],.6)],context)
    assert row["court"]==[0] and row["static"]==[]
