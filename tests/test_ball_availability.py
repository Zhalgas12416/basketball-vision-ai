import pytest

from evaluation.ball_availability import audit
from tests.test_court_audit import BALL, META, PERSON, frame


def observed(i, **changes):
    return frame(i, ball=dict(BALL, isDetected=1.0), gameClockStopped=False, **changes)


def test_flags_and_reconciliation():
    rows = [
        observed(0, homePlayers=[PERSON]),
        frame(1, ball=BALL),
        frame(2),
        frame(3, ball=dict(BALL, isDetected=True)),
        frame(4, ball=dict(BALL, isDetected=2)),
    ]
    s = audit(rows, META)
    assert [
        s[k]
        for k in (
            "frames",
            "present",
            "absent",
            "observed",
            "extrapolated",
            "malformed",
        )
    ] == [5, 4, 1, 1, 1, 2]
    assert s["players_detected"] == 1 and s["negative_z"] == 5 - 1
    assert not s["eligible"]


@pytest.mark.parametrize(
    "change",
    [
        {"period": 2},
        {"gameClockStopped": True},
        {"wallClock": 121},
        {"ball": {}},
        {"ball": BALL},
    ],
)
def test_break(change):
    rows = [observed(i) for i in range(7)]
    rows[3].update(change)
    assert audit(rows, META)["windows"] == 0


def test_disjoint_and_denominator():
    for n in (199, 699, 700):
        s = audit((observed(i) for i in range(n)), META)
        assert s["windows"] == n // 7 and s["eligible"] == (n >= 700)
        assert s["observed_runs"]["max"] == n


def test_gap_and_bracket():
    rows = [observed(i) for i in (0, 1, 2, 4, 5, 6, 7)]
    s = audit(rows, META)
    assert s["windows"] == 0 and s["missing_indices"] == 1
    rows[1]["ball"] = BALL
    assert audit(rows, META)["bracketed_extrapolated"] == 1
    rows[2]["gameClockStopped"] = True
    assert audit(rows, META)["bracketed_extrapolated"] == 0


def test_schema():
    with pytest.raises(ValueError):
        audit([frame(0, ball=None)], META)
    with pytest.raises(ValueError):
        audit([frame(0, ball=dict(BALL, xyz=[0, float("nan"), 1]))], META)
