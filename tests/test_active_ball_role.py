import pytest
from evaluation.active_ball_role import build_panel, summarize, panel_digest
from evaluation.hard_negative_queue import queue_digest


def inputs():
    q=[dict(row=0,source="dev",clip="1",frame="7",array_sha256="a"*64,xy=[0,0],kind="hard",score=.4),
       dict(row=1,source="dev",clip="1",frame="8",array_sha256="b"*64,xy=[0,0],kind="hard",score=.2),
       dict(row=2,source="dev",clip="1",frame="9",array_sha256="c"*64,xy=[0,0],kind="background",score=None)]
    review=dict(queue_sha256=queue_digest(q),reviewer="human",decisions={"0":"visible_ball","1":"verified_absent","2":"visible_ball"})
    raw=[["1","7",[[100,100,.4],None],[]],["1","8",[[100,100,.2]],[]],["1","9",[None],[]]]
    manifest=dict(split_plan=dict(development=["dev"],test=["held"]),excluded={"0":"unverified_absence","1":"unverified_absence","2":"unverified_absence"})
    return q,review,raw,manifest


def test_only_hard_visible_cases_and_exact_candidate():
    p=build_panel(*inputs())
    assert len(p["cases"])==1 and p["cases"][0]["queue_index"]==0
    assert p["cases"][0]["point"]==[100,100]
    assert p["cases"][0]["score"]==.4


def test_mismatch_and_nondev_fail():
    q,r,raw,m=inputs()
    raw[0][2][0][2]=.5
    with pytest.raises(ValueError):build_panel(q,r,raw,m)
    q,r,raw,m=inputs()
    q[0]["source"]="held";r["queue_sha256"]=queue_digest(q)
    with pytest.raises(ValueError):build_panel(q,r,raw,m)


def test_role_review_is_not_negative_training():
    p=build_panel(*inputs())
    r=dict(panel_sha256=panel_digest(p),reviewer="human",decisions={"role-001":"inactive"})
    result=summarize(p,r)
    assert result["counts"]=={"inactive":1}
    assert result["at_035"]=={"inactive":1}
    assert result["training_labels"]==[]
    r["draft"]=True
    with pytest.raises(ValueError):summarize(p,r)


def test_role_store_resume_and_final(tmp_path):
    import json
    from PIL import Image
    from evaluation.active_ball_role import RoleStore
    from evaluation.hard_negative_queue import file_sha
    p=build_panel(*inputs())
    c=p["cases"][0]
    (tmp_path/"panel.json").write_text(json.dumps(p))
    for k,size in (("scene",(1920,1080)),("patch",(640,640))):
        Image.new("RGB",size).save(tmp_path/c[k])
    receipt=dict(panel_sha256=panel_digest(p),image_sha256={c[k]:file_sha(tmp_path/c[k]) for k in ("scene","patch")})
    (tmp_path/"receipt.json").write_text(json.dumps(receipt))
    s=RoleStore(tmp_path,panel_digest(p),file_sha(tmp_path/"receipt.json"))
    s.decide(0,"inactive","human")
    s=RoleStore(tmp_path)
    assert s.pending() is None and s.decisions=={"role-001":"inactive"}
    assert s.finish().exists()
    assert RoleStore(tmp_path).done
    with pytest.raises(ValueError):s.decide(0,"active","human")
