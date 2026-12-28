import copy
import pytest

from evaluation.shot_review_fusion import fuse, compare, validate_summary


def event(i,a,b,**kw):
    return dict(event_id=i,event_type="SHOT_ATTEMPT",status="REVIEW",
                start_frame_id=a,end_frame_id=b,outcome="MADE",points=3,
                team="A",player_id="A#7",**kw)


def test_closed_overlap_and_no_automatic_credit():
    a=[event("a",10,20)]
    p=[event("p",20,24),event("q",40,44)]
    before=copy.deepcopy((a,p))
    result=fuse(a,p,0,100)
    assert (a,p)==before
    assert [(x["start_frame_id"],x["end_frame_id"]) for x in result]==[(10,20),(40,44)]
    assert result[0]["sources"]==["adaptive:a","pilot:p"]
    for x in result:
        assert x["status"]=="REVIEW"
        assert x["outcome"]=="UNKNOWN"
        assert all(x[k] is None for k in ("points","team","player_id"))


def test_ambiguous_overlap_no_merge_or_shift():
    a=[event("a",10,15),event("b",18,22)]
    p=[event("p",14,19)]
    result=fuse(a,p,0,100)
    assert len(result)==2
    assert [(x["start_frame_id"],x["end_frame_id"]) for x in result]==[(10,15),(18,22)]
    assert all(x["ambiguous_cross_source"] for x in result)


def test_disjoint_never_suppressed_just_because_close():
    result=fuse([event("a",10,15)], [event("b",16,18)],0,100)
    assert len(result)==2


def test_duplicate_event_id_rejected():
    with pytest.raises(ValueError,match="duplicate"):
        fuse([event("a",10,15),event("a",18,20)],[],0,100)


def test_non_review_input_and_invalid_bounds_rejected():
    e=event("a",10,15);e["status"]="CONFIRMED"
    with pytest.raises(ValueError,match="review"):
        fuse([e],[],0,100)
    with pytest.raises(ValueError,match="bounds"):
        fuse([], [event("p",90,105)],0,100)


def test_exhaustive_vs_outside():
    a=[event("a",10,11)]
    p=[event("p",30,31),event("q",70,71)]
    ref={"first_frame_id":0,"last_frame_id":100,"coverage_intervals":{"SHOT_ATTEMPT":[[0,50]]},
         "events":[event("r1",9,12),event("r2",29,32)]}
    report=compare(a,p,fuse(a,p,0,100),ref)
    assert report["adaptive"]["inside_matches"]==1
    assert report["union"]["inside_matches"]==2
    assert report["union"]["inside_precision"]==1
    assert report["union"]["outside_proposals"]==1
    assert report["union"]["outside_matches"]==0
    assert report["union"]["confirmed"]==0


def test_summary_and_clock_bounds_must_match():
    s={"source_sha256":"a","camera_sha256":"b","first":0,"last":100,"frames":101,"attempts":2}
    validate_summary(s,"a","b",0,100,2)
    with pytest.raises(ValueError,match="summary"):
        validate_summary(s,"other","b",0,100,2)
