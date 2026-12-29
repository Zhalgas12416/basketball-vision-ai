import numpy as np
from evaluation.c2bp import proposals, choose, steps, TARGETS
from evaluation import c2bo as bo

def test_steps_are_native_contiguous_and_bracketed():
    a,b=steps(1,19),steps(37,19)
    assert a[0]==1 and a[-1]==19 and b[0]==37 and b[-1]==19
    assert max(abs(x-y) for x,y in zip(a,a[1:]))<=3
    assert len(TARGETS)==23 and not set(TARGETS)&set(bo.MIDPOINTS)

def test_both_sides_required_and_existing_preserved(monkeypatch):
    from evaluation import c2bp as p
    monkeypatch.setattr(p.bl,"court_ok",lambda box:True)
    monkeypatch.setattr(p.bn,"reject",lambda *a:False)
    old=dict(n=38,boxes=[([100,100,140,180],.8)],after=[0])
    raw=[([200,100,240,180],.2),([101,101,141,181],.4)]
    support=[([200,100,240,180],[201,100,241,180]),([100,100,140,180],[101,100,141,180])]
    boxes,indices=choose(old,raw,support,[])
    assert boxes[0]==old["boxes"][0] and indices==[0,1]
    assert boxes[1]==raw[0]
    assert choose(old,raw,[],[])[1]==[0]
    assert choose(old,raw,[([200,100,240,180],[250,100,290,180])],[])[1]==[0]
