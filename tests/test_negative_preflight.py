import numpy as np
import pytest
from evaluation.negative_preflight import decisions, summarize


def fake(obj,ball,other=0):
    a=np.zeros((1,8400,15),dtype=np.float32)
    a[0,0,:7]=[320,320,10,10,obj,ball,other]
    return a


def test_threshold_and_class_gate():
    assert decisions(fake(.5,.8))=={"0.05":True,"0.35":True,"0.42":False}
    assert not any(decisions(fake(.5,.8,.9)).values())


def test_preflight_stop_and_counts():
    rows=[{"group":0,"kind":"hard"},{"group":1,"kind":"background"},{"group":2,"kind":"hard"}]
    r=summarize(rows,[decisions(fake(.5,.8)),decisions(fake(.1,.6)),decisions(fake(.4,.1))])
    assert r["total"]=={"0.05":2,"0.35":1,"0.42":0}
    assert not r["fit_justified"]
    assert summarize(rows,[decisions(fake(.7,.8))]*3)["fit_justified"]


def test_invalid_shape():
    with pytest.raises(ValueError):decisions(np.zeros((1,3,15)))
