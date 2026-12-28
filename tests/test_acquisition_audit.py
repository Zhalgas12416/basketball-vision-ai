from dataclasses import replace

import pytest

from evaluation.acquisition_audit import Person, Tick, measure, proposals


def tick(i, step=40):
    p = Person("t", "A", True, (0, 0, 50, 100))
    return Tick("clip", i, i * step / 1000, "wide", (p,), (25, 36), "DETECTED", True)


def gap(row):
    return replace(row, xy=None, source="MISSING", accepted=False)


@pytest.mark.parametrize(
    "n,step,holes",
    [(3, 25, ()), (3, 40, ()), (3, 60, ()), (3, 40, (1,)), (4, 40, (1, 2))],
)
def test_review(n, step, holes):
    rows = [tick(i, step) for i in range(n)]
    for i in holes:
        rows[i] = gap(rows[i])
    original = rows.copy()
    assert list(proposals(rows)) == [(n - 1, "t", "A", "gap" if holes else "streak")]
    assert rows == original


@pytest.mark.parametrize(
    "issue",
    [
        "single",
        "pair",
        "owner",
        "role",
        "team",
        "unknown",
        "official",
        "contest",
        "free",
        "absent",
        "rejected",
        "long",
        "skip",
        "reverse",
        "anchor",
        "cut",
        "clip",
        "jump",
        "predicted",
        "assigned",
        "missing_anchor",
        "duplicate",
    ],
)
def test_block(issue):
    a, b, c = map(tick, range(3))
    p = b.people[0]
    other = replace(p, temp="other")
    rows = [a, b, c]
    changes = {
        "owner": {"people": (other,)},
        "role": {"people": (replace(p, eligible=False),)},
        "team": {"people": (replace(p, team="B"),)},
        "unknown": {"people": (replace(p, team=None),)},
        "official": {"people": (p, replace(other, eligible=False))},
        "contest": {"people": (p, other)},
        "free": {"xy": (200, 200)},
        "duplicate": {"people": (p, p)},
        "absent": {"people": ()},
        "rejected": {"accepted": False},
        "skip": {"frame": 7},
        "reverse": {"time": -1},
        "anchor": {"anchor": "other"},
        "cut": {"cut": True},
        "clip": {"clip": "other"},
        "missing_anchor": {"anchor": None},
        "jump": {"people": (replace(p, bbox_xyxy=(200, 0, 250, 100)),)},
    }
    if issue in changes:
        if issue in ("absent", "jump", "role", "unknown", "team", "owner"):
            b = gap(b)
        rows[1] = replace(b, **changes[issue])
    elif issue == "long":
        rows = [a, gap(b), replace(c, time=0.121)]
    elif issue == "predicted":
        rows = [replace(x, source="PREDICTED", accepted=False, xy=None) for x in rows]
    elif issue == "assigned":
        rows[-1] = replace(c, assigned=True)
    else:
        rows = rows[: 1 if issue == "single" else 2]
    assert not list(proposals(rows))


def test_direct_only():
    assert measure(replace(tick(0), source="PREDICTED"))[0] != "NEAR"
    assert measure(replace(tick(0), xy=(float("nan"), 0)))[0] != "NEAR"
    assert measure(replace(tick(0), xy=(100, 90)))[0] == "FREE"
