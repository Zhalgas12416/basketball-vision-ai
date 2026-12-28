import json
from pathlib import Path
import pytest
from evaluation.shot_adjudication import build_panel, digest, summarize, make_html, validate_receipt


def row(i,a,b):
    return dict(event_id=f"candidate:{i}",event_type="SHOT_ATTEMPT",status="REVIEW",
                outcome="UNKNOWN",team=None,player_id=None,recipient_id=None,points=None,
                start_frame_id=a,end_frame_id=b,sources=["secret"])


def panel():
    return build_panel(dict(review_queue=[row(1,110,120),row(2,130,140),row(3,200,210)]),
                       "a"*64,"b"*64,100,300)


def test_panel_clamps_context_and_uses_opaque_ids():
    p=panel()
    assert p["cases"][0]["clip_first"]==100
    assert p["cases"][-1]["clip_last"]==300
    assert p["cases"][0]["clip"]=="shot-001.mp4"
    assert p["cases"][0]["id"]=="shot-001"
    assert "candidate:1" not in make_html(p)
    assert "secret" not in make_html(p)


@pytest.mark.parametrize("mutation",[{"status":"CONFIRMED"},{"outcome":"MADE"},{"points":2},{"player_id":"p"},{"start_frame_id":99}])
def test_no_credit_or_bad_bounds(mutation):
    r=row(1,110,120);r.update(mutation)
    with pytest.raises(ValueError):
        build_panel(dict(review_queue=[r]),"a"*64,"b"*64,100,300)


def labels(p):
    return dict(panel_sha256=digest(p),reviewer="human",decisions={
        "shot-001":{"decision":"made","duplicate_of":None},
        "shot-002":{"decision":"duplicate","duplicate_of":"shot-001"},
        "shot-003":{"decision":"shot_unknown","duplicate_of":None}})


def test_duplicate_and_unknown_not_scoring_credit():
    p=panel(); output=summarize(p,labels(p))
    assert output["unique_reviewed_attempts"]==2
    assert output["outcome_counts"]=={"made":1,"missed":0,"shot_unknown":1}
    assert output["duplicate_count"]==1
    assert output["credits"]==[]


@pytest.mark.parametrize("bad",[{"decision":"duplicate","duplicate_of":"shot-002"},
                                {"decision":"duplicate","duplicate_of":"shot-003"},
                                {"decision":"made","duplicate_of":"shot-001"},
                                {"decision":"invent","duplicate_of":None}])
def test_bad_links(bad):
    p=panel(); d=labels(p);d["decisions"]["shot-002"]=bad
    # Unknown outcome is still a valid unique attempt, so make it uncertain in
    # the invalid-target case.
    d["decisions"]["shot-003"]["decision"]="uncertain"
    with pytest.raises(ValueError):
        summarize(p,d)


def test_missing_draft_pin_reviewer_fail():
    p=panel()
    for change in [{"draft":True},{"panel_sha256":"0"*64},{"reviewer":""},
                   {"decisions":{}}]:
        d=labels(p);d.update(change)
        with pytest.raises(ValueError):
            summarize(p,d)


def test_receipt_requires_exact_inventory_and_hashes(tmp_path):
    from evaluation.shot_adjudication import file_sha
    p=panel(); receipt={"panel_sha256":digest(p),"clips":{}}
    for c in p["cases"]:
        f=tmp_path/c["clip"]; f.write_bytes(c["id"].encode())
        receipt["clips"][c["clip"]]={"sha256":file_sha(f),"frames":c["clip_last"]-c["clip_first"]+1}
    validate_receipt(p,receipt,tmp_path)
    (tmp_path/p["cases"][0]["clip"]).write_bytes(b"tampered")
    with pytest.raises(ValueError):
        validate_receipt(p,receipt,tmp_path)


def test_silent_clip_native_clock(tmp_path):
    import av
    import numpy as np
    from fractions import Fraction
    from evaluation.shot_adjudication import render_clips
    source=tmp_path/"source.mp4"
    with av.open(str(source),"w") as video:
        stream=video.add_stream("libx264",rate=30)
        stream.width=64;stream.height=64;stream.pix_fmt="yuv420p"
        for i in range(180):
            frame=av.VideoFrame.from_ndarray(np.full((64,64,3),i%255,np.uint8),format="rgb24")
            frame.pts=i;frame.time_base=Fraction(1,30)
            for packet in stream.encode(frame):video.mux(packet)
        for packet in stream.encode():video.mux(packet)
    p=build_panel(dict(review_queue=[row(1,100,110)]),"a"*64,"b"*64,5,179)
    out=tmp_path/"review";out.mkdir()
    receipt=render_clips(source,p,out)
    assert receipt["clips"]["shot-001.mp4"]["frames"]==170
    validate_receipt(p,receipt,out)
