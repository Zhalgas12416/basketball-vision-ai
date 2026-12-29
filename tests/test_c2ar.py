"""Invented MOT rows and post-NMS detections only."""
from dataclasses import replace

import pytest

from evaluation import c2ar as t

S = t.Schema(1, 1, "xywh", ",", {("P",): "player", ("I",): "ignored", ("?",): "unknown"})


def data():
    text = "\n".join(f"1,{i},{1+i*30},1,10,10,P" for i in range(6))
    truth = {k: t.parse(text, S) for k in t.CLIPS}
    return truth, {(k, 0): True for k in t.CLIPS}, [(k, 0, []) for k in t.CLIPS]


def test_origins_and_edges():
    for layout, text in [("xywh", "1,7,1271,711,10,10,P"),
                         ("xyxy-inclusive", "1,7,1271,711,1280,720,P"),
                         ("xyxy-exclusive", "1,7,1271,711,1281,721,P")]:
        assert t.parse(text, replace(S, layout=layout))[0][7][1] == (1270, 710, 1280, 720)
    assert t.parse("0 0 0 0 1 1", t.Schema(0, 0, "xywh", "space", {(): "player"}))[0][0][1] == (0,0,1,1)


@pytest.mark.parametrize("row", ["", "1,2,3", "1,2,1,1,0,1,P", "0,1,1,1,1,1,P",
                                 "1,1,1,1,nan,4,P", "1,1,1,1,1281,10,P",
                                 "1,1,1,1,5,5,1", "1,1,1,1,1,1,P,2",
                                 "1,1,1,1,2,2,P\n1,1,2,2,2,2,P",
                                 "1,1,1,1,2,2,P\n1,2,1,1,2,2,P"])
def test_bad_rows(row):
    with pytest.raises(ValueError):
        t.parse(row, S)


def test_frozen_ranks():
    assert t.sample({30, 1, 9}) == (1, 9, 30)
    assert t.sample(range(0, 398, 2)) == tuple(range(0, 397, 4))


def test_boundary_and_extras():
    truth, complete, pred = data()
    pred[0][2].extend([((0,0,5,10), .5), ((0,0,4,10), .8)])
    m = t.score(truth, complete, pred)
    assert m["per_clip"][pred[0][0]] == dict(frames=1, tp=1, fp=1, fn=5, precision=.5, recall=1/6)
    assert m["pooled"]["recall"] == 1/18
    assert m["per_clip"][pred[1][0]]["precision"] is None


def test_collision_maximizes_matches():
    truth, complete, pred = data()
    truth[pred[0][0]][0][1] = ("player", (4,0,14,10))
    pred[0][2].extend([((1,0,11,10), .9), ((0,0,8,10), .8)])
    assert t.score(truth, complete, pred)["pooled"]["tp"] == 2


@pytest.mark.parametrize("fault", ["unknown", "ignored", "short", "missing", "unverified",
                                   "wrong_id", "extra", "order", "score", "other_clip"])
def test_fail_closed(fault):
    truth, complete, pred = data()
    key = pred[0][0]
    if fault in ("unknown","ignored"):
        truth[key][0][0] = (fault, (0,0,10,10))
    elif fault == "short":
        truth[key][0].pop(0)
    elif fault == "missing":
        pred.pop()
    elif fault == "unverified":
        complete.clear()
    elif fault == "wrong_id":
        pred[0] = (key, 1, [])
    elif fault == "extra":
        pred.append(pred[0])
    elif fault == "order":
        pred.reverse()
    elif fault == "score":
        pred[0][2].append(((0,0,10,10), .499))
    else:
        truth["other"] = truth.pop(key)
    with pytest.raises(ValueError):
        t.score(truth, complete, pred)


def test_asset_and_config():
    from adapters import yolox
    from configs import config
    assert (yolox.SHA256, config.PERSON_MIN_SCORE, config.NMS_IOU) == (t.MODEL_SHA256, t.PERSON, t.NMS)


def test_real_refused(capsys):
    with pytest.raises(SystemExit) as err:
        t.main(["collect"])
    assert err.value.code == 2 and "disabled" in capsys.readouterr().err

def test_git_blob_identity(monkeypatch):
    # Well-known Git object for the ASCII bytes "test content" plus LF.
    monkeypatch.setattr(t, "CLIPS", {"synthetic": "d670460b4b4aece5915caf5c68d12f560a9fe3e4"})
    t.verify_blob("synthetic", b"test content\n")
    with pytest.raises(ValueError):
        t.verify_blob("synthetic", b"test content\r\n")
    with pytest.raises(ValueError):
        t.verify_blob("substitution", b"test content\n")
