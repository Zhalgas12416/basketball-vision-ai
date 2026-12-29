import numpy as np
from evaluation.c2bh import retained

def test_fixed_threshold_inclusive():
    assert retained([.24,.25,.8],.25)==[1,2]

def test_scores_reject_invalid():
    import pytest
    with pytest.raises(ValueError):
        retained([.4,float("nan")],.25)
    with pytest.raises(ValueError):
        retained([1.1],.25)


def test_real_frame_adapter(monkeypatch):
    from evaluation import c2bh as m
    monkeypatch.setattr(m,"score_role",lambda model,x: np.full(len(x),.5))
    assert m.filter_frame(np.zeros((100,100,3),np.uint8),[([10,10,40,80],.8)],{},1,30)==[.5]