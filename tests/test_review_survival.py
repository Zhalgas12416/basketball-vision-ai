"""Synthetic inputs only."""

from copy import deepcopy

import pytest

from evaluation import review_survival as r


def example(name):
    args = next(a for a in r.challenge() if a[0] == name)
    return r.possession_rows(*r.challenge_data(*args)[0])


@pytest.mark.parametrize(
    "name,kind",
    [
        ("diagonal-25-0", "PASS"),
        ("switch-50-180", "TURNOVER"),
        ("arc-60-440", "SHOT_ATTEMPT"),
    ],
)
def test_review_contract(name, kind):
    rows = example(name)
    original = deepcopy(rows)
    (event,) = r.proposals(rows, r.HOOP)
    assert rows == original
    assert event["event_type"] == kind and event["status"] == "REVIEW"
    assert event["outcome"] in (None, "UNKNOWN") and event["points"] is None
    assert not r.box_scores([event])["contributions"]
    assert [v["frame_id"] for v in event["evidence"]] == [
        v["frame_id"] for v in rows if v["ball_u"] is not None
    ]
    for row in rows:
        row.update(shot_outcome="MADE", point_value=3)
    assert list(r.proposals(rows, r.HOOP)) == [event]


def test_invalid_evidence():
    rows = example("diagonal-25-0")
    for i, data in [
        (0, {"ball_u": None, "ball_v": None}),
        (3, {"ball_u": None, "ball_v": None}),
        (3, {"timestamp_s": 0.9}),
        (2, {"state": "CONTESTED"}),
        (3, {"clip_id": "other"}),
        (1, {"ball_v": float("nan")}),
    ]:
        changed = deepcopy(rows)
        changed[i].update(data)
        assert not list(r.proposals(changed, r.HOOP))


def test_fixed_cases():
    fixtures = list(r.challenge())
    assert len({a[0] for a in fixtures}) == 39
    assert sum(a[-1] is None for a in fixtures) == 12
    assert fixtures == list(r.challenge())


def test_paired_audit(tmp_path):
    result = r.audit(tmp_path / "run")
    c = result["fixed"]["counts"]
    assert c["drop"]["references"] - c["drop"]["before"] == 40
    assert c["pause"]["references"] - c["pause"]["before"] == 31
    assert len(result["cases"]) == 152
    for arm in ("clean", "temporary", "offset"):
        assert c[arm]["before"] == c[arm]["after"]
    for section in ("fixed", "challenge"):
        assert not result[section]["losses"]
        assert not result[section]["violations"]
        assert not result[section]["extra"]
    assert result["pass_gate"] == (result["recovered"] >= 15)
