"""Mock records only, no detector or external files."""
import pytest

from evaluation import c2as as s


def sample():
    boxes = {i: ("player", (10*i, 0, 10*i+10, 10)) for i in range(1, 7)}
    return {0: boxes, 2: boxes.copy()}


def test_approved_scope():
    before = s.ar.CLIPS.copy()
    result = s.partial_score(sample(), [[s.S1, 0, [[[10,0,15,10], .5]]], [s.S1, 2, []]])
    assert result["tp"] == 1 and result["fn"] == 11
    assert s.ar.CLIPS == before and len(before) == 3


@pytest.mark.parametrize("fault", ["missing", "other", "id", "repeat"])
def test_reject(fault):
    rows = sample()
    preds = [[s.S1, 0, []], [s.S1, 2, []]]
    if fault == "missing":
        preds.pop()
    elif fault == "other":
        preds[1][0] = list(s.ar.CLIPS)[1]
    elif fault == "id":
        rows[2][8] = rows[2].pop(1)
    else:
        preds[1][1] = 0
    with pytest.raises(ValueError):
        s.partial_score(rows, preds)


def test_no_rerun(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "ROOT", tmp_path)
    (tmp_path/"predictions.json").touch()
    with pytest.raises(ValueError, match="Already run"):
        s.execute("wrong")
