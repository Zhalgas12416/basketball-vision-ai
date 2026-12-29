from evaluation.c2bm import choose, classify_summary

def test_fixed_balanced_sample():
    pool=[dict(n=i,matched=i<16,j=i,box=[1,1,2,2]) for i in range(48)]
    m=choose(pool)
    assert len(m)==48 and sum(x["matched"] for x in m)==16
    assert m==choose(pool)
    assert [x["id"] for x in m]==list(range(1,49))

def test_label_coverage_and_separation():
    import pytest
    m=[dict(id=1,matched=False,max_iou=.1),dict(id=2,matched=True,max_iou=.6)]
    x=classify_summary(m,{"1":"official","2":"player_like"})
    assert x["unmatched"]=={"official":1} and x["matched"]=={"player_like":1}
    with pytest.raises(ValueError):classify_summary(m,{"1":"official"})
