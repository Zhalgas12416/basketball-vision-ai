"""Entirely synthetic. No Torch, media, model or private input."""
import json

import numpy as np
import pytest

from evaluation import c2ao as a


def outputs():
    return [(offset, np.zeros((8400, 6), np.float32)) for offset in a.GRID]


def test_native_grid():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[440, 512] = (1, 2, 3)
    masks = np.zeros(frame.shape[:2], int)
    offsets = []
    for (x, y), tile in a.tiles(frame):
        offsets.append((x, y))
        assert tile.shape == (3, 640, 640) and tile.dtype == np.float32
        if (x, y) == (512, 440):
            assert list(tile[:, 0, 0]) == [1, 2, 3]
        masks[y:y+640, x:x+640] += 1
    assert masks.min() == 1
    assert offsets == [(x, y) for y in (0, 440) for x in (0, 512, 1024, 1280)]
    with pytest.raises(ValueError):
        list(a.tiles(frame[:-1]))


def test_threshold_joint_and_ties():
    out = outputs()
    assert a.select(out) is None
    out[0][1][0] = [640, 1, 20, 20, 1, 1]
    out[0][1][1] = [2, 1, 0, 20, 1, 1]
    out[0][1][2] = [3, 1, 20, 20, .99, .35]
    out[1][1][0] = [0, 0, 30, 30, 1, .35]
    out[1][1][1] = [1, 0, 30, 30, 1, .35]
    out[7][1][0] = [639, 639, 30, 30, 1, .35]
    assert a.select(out)[:2] == [512, 0]
    out[7][1][0, 5] = .36
    assert a.select(out)[:2] == [1919, 1079]


@pytest.mark.parametrize("fault", ["order", "short", "nan", "shape", "score"])
def test_invalid_tiles(fault):
    out = outputs()
    if fault == "order":
        out.reverse()
    elif fault == "short":
        out.pop()
    elif fault == "nan":
        out[0][1][0, 0] = np.nan
    elif fault == "shape":
        out[1] = (a.GRID[1], out[1][1][:100])
    else:
        out[0][1][0, 4] = 1.1
    with pytest.raises(ValueError):
        a.select(out)


def evaluate(items):
    return a.score(*items, [a.digest(v) for v in items], a.NOW)


def test_pairing_and_denominators():
    data = a.fixture()
    report = evaluate(data)
    assert len(report["games"]) == 3
    assert report["pooled"]["AL_vs_AJ_16px"] == dict(recovered=60, lost=30, shared=120)
    for game in report["games"].values():
        m = game["AL-complete"]
        assert (m["hit8"], m["hit16"], m["hit32"]) == (0, 60, 60)
        assert m["partial_recall"] == 1 and m["visible_recall"] == 50/60
        assert (m["positives"], m["absent"]) == (70, 35)
    rows = data[2]["rows"]
    for i in (0, 70, 105, 106):
        rows[i]["outputs"]["AJ-treatment"] = [117, 100, .9]
    m = evaluate(data)["pooled"]["AJ-treatment"]
    assert (m["tp"], m["fp"], m["fn"], m["wrong"]) == (149, 2, 61, 1)
    assert m["precision"] == 149/151 and m["absent_fpr"] == 1/105
    assert m["occluded_outputs"] == m["unresolved_outputs"] == 1


@pytest.mark.parametrize("key", ["fixture", "recording_id", "sha256", "game_id", "origin"])
def test_collision(key):
    plan, labs, _ = a.fixture()
    plan["games"][0][key] = plan["history"][0][key]
    with pytest.raises(ValueError, match="Repeated"):
        a.validate(plan, labs, a.NOW)


@pytest.mark.parametrize("bad", ["equal", "before", "scheduled", "rights", "zone", "lineage", "tipoff"])
def test_provenance(bad):
    plan, labs, _ = a.fixture()
    g = plan["games"][0]
    e = g["occurrence"]
    if bad in ("equal", "before", "tipoff"):
        g["recording_start"] = "2026-12-29T07:22:00Z" if bad == "equal" else "2026-12-29T07:21:59Z"
        if bad == "tipoff":
            g["fixture"] = "2026-12-29|green|gold"
            e["actual_start"] = "2026-12-29T07:22:00Z"
    elif bad == "scheduled":
        e["status"] = "scheduled"
    elif bad == "rights":
        e["rights_evidence"] = ""
    elif bad == "zone":
        e["timezone"] = "Asia/Hong_Kong"
    else:
        g["lineage_verified"] = False
    for l in labs:
        l["selection_sha256"] = a.digest(plan)
    with pytest.raises(ValueError):
        a.validate(plan, labs, a.NOW)


@pytest.mark.parametrize("change", ["pts", "blind", "labels", "arms", "cache", "pixel", "order",
                                     "quota", "positives", "freeze", "selection", "games", "pseudo"])
def test_reject_mixed_inputs(change):
    plan, labs, cache = data = a.fixture()
    lab = labs[0]
    rows = cache["rows"]
    if change == "pts":
        lab["labels"][0]["source_pts"] += 1
    elif change == "blind":
        lab["blind"] = False
    elif change == "labels":
        lab["labels"].pop()
    elif change == "arms":
        cache["arms"]["AJ-treatment"] = "0"*64
    elif change == "cache":
        rows.pop()
    elif change == "pixel":
        rows[0]["frame"] = dict(rows[0]["frame"], pixel_sha256="b"*64)
    elif change == "order":
        rows.reverse()
    elif change == "quota":
        for row in lab["labels"][70:]:
            row["state"] = "occluded"
    elif change == "positives":
        for row in lab["labels"][:11]:
            row.update(state="unresolved", u=None, v=None)
    elif change == "freeze":
        cache["freeze"] = "C2Q"
    elif change == "selection":
        cache["selection"] = "changed"
    elif change == "games":
        plan["games"].pop()
    else:
        lab["labels"][0]["prediction"] = 1
    with pytest.raises(ValueError):
        evaluate(data)


def test_locked_cache():
    data = a.fixture()
    pins = [a.digest(v) for v in data]
    data[2]["rows"][0]["outputs"]["AJ-treatment"] = None
    with pytest.raises(ValueError, match="digest"):
        a.score(*data, pins, a.NOW)


def test_cli(capsys):
    a.main(["synthetic"])
    first = capsys.readouterr().out
    a.main(["synthetic"])
    assert capsys.readouterr().out == first
    assert json.loads(first)["scope"].startswith("SYNTHETIC ONLY")
    with pytest.raises(SystemExit) as error:
        a.main(["collect"])
    assert error.value.code == 2
