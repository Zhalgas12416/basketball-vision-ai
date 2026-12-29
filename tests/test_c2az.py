import numpy as np
import pytest
from evaluation import c2az as a


def raw():
    return np.zeros((8400,6),dtype=np.float32)


def outputs(overrides=None):
    overrides=overrides or {}
    for i,offset in enumerate(a.GRID):
        yield offset,overrides.get(i,raw())


def test_native_cover_and_order():
    assert len(a.GRID)==32 and a.GRID[0]==(0,0) and a.GRID[-1]==(3200,1520)
    assert a.anchors(640)==(0,)
    assert all(0<q-p<=512 for xs in (a.anchors(3840),a.anchors(2160)) for p,q in zip(xs,xs[1:]))
    assert len(set(a.IDS))==25 and a.IDS[0]==1 and a.IDS[-1]==900


def test_exact_best_and_unclipped_edge():
    p=raw();q=raw()
    p[0]=[0,0,40,40,.9,.9];q[0]=[639,639,40,40,.95,.95]
    out=a.select(outputs({0:p,31:q}))
    assert out[:2]==[3839,2159]


def test_tie_and_invalid_geometry():
    p=raw();q=raw()
    p[0]=[640,100,10,10,1.,1.] # invalid center
    p[1]=[10,20,30,40,.7,.8]
    p[2]=[11,21,30,40,.7,.8]
    q[0]=[100,200,10,10,.7,.8]
    assert a.select(outputs({0:p,1:q}))[:2]==[10,20]


def test_threshold_and_malformed():
    assert a.select(outputs()) is None
    p=raw();p[0]=[1,1,1,1,.35,1.]
    assert a.select(outputs({0:p}))[:2]==[1,1]
    p[0,4]=1.01
    with pytest.raises(ValueError):a.select(outputs({0:p}))
    with pytest.raises(ValueError):a.select(iter([((0,0),raw())]))
    with pytest.raises(ValueError):a.select(iter([((1,0),raw())]))


def test_positive_only_score_and_missing():
    labels={n:(100.,100.) for n in a.IDS}
    p={n:None for n in a.IDS}
    assert a.positive_score(p,labels)["emitted_hit_precision"] is None
    for n in a.IDS[:15]:p[n]=[116.,100.,.5]
    p[a.IDS[15]]=[130.,100.,.5]
    s=a.positive_score(p,labels)
    assert (s["hits_8"],s["hits_16"],s["hits_32"],s["wrong_16"],s["missing"])==(0,15,16,1,9)
    assert s["diagnostic_pass"] and s["emitted_hit_precision"]==15/16
    del p[a.IDS[0]]
    with pytest.raises(ValueError):a.positive_score(p,labels)


def test_paired_arm_exact_call_count_and_cleanup(monkeypatch):
    import sys
    from types import SimpleNamespace
    lifecycle=[]
    class Backend:
        def __init__(self,arm,deps):self.n=0
        def start(self):lifecycle.append("start")
        def decode(self,tile):
            self.n+=1
            return raw()
        def close(self):lifecycle.append(("close",self.n))
    monkeypatch.setitem(sys.modules,"evaluation.c2aq",SimpleNamespace(_Backend=Backend))
    monkeypatch.setattr(a,"frames",lambda pins:iter((n,n,"pin",None) for n in a.IDS))
    monkeypatch.setattr(a,"candidates",lambda bgr:iter((offset,None) for offset in a.GRID))
    deps=SimpleNamespace(torch=SimpleNamespace(cuda=SimpleNamespace(max_memory_reserved=lambda:0)))
    report=a.run_arm("AJ-treatment",deps,{})
    assert report["calls"]==800 and len(report["rows"])==25
    assert lifecycle==["start",("close",800)]


def test_cleanup_after_backend_error(monkeypatch):
    import sys
    from types import SimpleNamespace
    lifecycle=[]
    class Backend:
        def __init__(self,arm,deps):pass
        def start(self):lifecycle.append("start")
        def decode(self,tile):raise RuntimeError("failure")
        def close(self):lifecycle.append("close")
    monkeypatch.setitem(sys.modules,"evaluation.c2aq",SimpleNamespace(_Backend=Backend))
    monkeypatch.setattr(a,"frames",lambda pins:iter([(a.IDS[0],0,"pin",None)]))
    monkeypatch.setattr(a,"candidates",lambda bgr:iter((offset,None) for offset in a.GRID))
    with pytest.raises(RuntimeError):a.run_arm("AL-complete",None,{})
    assert lifecycle==["start","close"]
