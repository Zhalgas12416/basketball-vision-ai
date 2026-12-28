import pytest
from evaluation.partial_transition_sessions import choose_targets, freeze_session, validate_annotations, session_digest
from fractions import Fraction


def sample():
    ticks=list(range(0,3000,100))
    doc=dict(schema="basketball.ball.v1",mode="blind",sha256="dev",width=1920,height=1080,time_base=[1,1000],origin_pts=0,seed=1,seconds=3,stride=5,
             clips=[dict(file="clip_001.mp4",start_s=0,source_pts=ticks,targets=[5,10,15,20])],
             labels={str(i):dict(clip=0,clip_frame=j,source_pts=ticks[j],state=st)
                     for i,(j,st) in enumerate(zip([5,10,15,20],["visible","partial","occluded","visible"]))})
    rows=[dict(session="s",source="dev",clip="0",frame=str(j),source_pts=str(ticks[j]),sample=str(i+1),state=st,uncertain="0")
          for i,(j,st) in enumerate(zip([5,10,15,20],["visible","partial","occluded","visible"]))]
    return rows,{"s":doc}


def test_new_targets_exclude_existing_and_only_same_session():
    r,docs=sample();p=choose_targets(r,docs,["dev"],limit=20)
    assert all(x["frame"] not in {5,10,15,20} for x in p["selected"])
    assert all(x["session"]=="s" for x in p["selected"])
    assert len(p["selected"])<=4
    times=sorted(x["source_pts"] for x in p["selected"])
    assert all(b-a>=250 for a,b in zip(times,times[1:]))


def test_session_is_blind_and_original_unchanged():
    r,docs=sample();p=choose_targets(r,docs,["dev"])
    s=freeze_session(docs["s"],p["selected"],"group")
    assert not s["labels"] and s["mode"]=="blind"
    assert docs["s"]["labels"]
    assert len(s["clips"][0]["targets"])==len(p["selected"])
    pin=session_digest(s)
    for i,j in enumerate(s["clips"][0]["targets"]):
        s["labels"][str(i)]=dict(clip=0,clip_frame=j,source_pts=s["clips"][0]["source_pts"][j],state="partial",u=10,v=10,diameter=8)
    assert validate_annotations(s,pin)["partial"]==len(p["selected"])
    s["labels"]["0"]["source_pts"]=-1
    with pytest.raises(ValueError):validate_annotations(s,pin)
