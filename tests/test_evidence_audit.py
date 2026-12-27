import pytest

from evaluation import evidence_audit as a


@pytest.mark.parametrize(
    "name", ["pass", "made", "unverified", "miss", "assist", "opponent", "contested"]
)
def test_baselines(tmp_path, name):
    result = a.case(tmp_path, name, "clean", 0)
    assert result["clean_match"]
    assert result["points"] == (2 if name in ("made", "assist") else 0)
    assert result["counts"]["confirmed"] == {
        "pass": 1,
        "made": 1,
        "assist": 2,
        "miss": 1,
    }.get(name, 0)
    assert result["counts"]["review"] == int(
        name in ("unverified", "assist", "miss", "opponent")
    )


def test_single_changes():
    rows = a.inputs("pass", "clean", 0)
    for i in range(4):
        changed = a.inputs("pass", "drop", i)
        assert changed[:2] == rows[:2]
        assert changed[2][i]["raw_u"] is None and not changed[2][i]["accepted"]
        assert sum(b["accepted"] for b in changed[2]) == 3
    assert a.inputs("pass", "offset", 1)[2][1]["raw_u"] == rows[2][1]["raw_u"] + 60
    t, p, b = a.inputs("pass", "temporary", 0)
    assert p[0]["persistent_id"] is None and p[0]["temp_track_id"] and b == rows[2]
    t, p, b = a.inputs("pass", "pause", 1)
    assert t[1]["timestamp_s"] == b[1]["timestamp_s"] == 0.44
    assert t[3]["timestamp_s"] == p[-1]["timestamp_s"]
    assert rows == a.inputs("pass", "clean", 0)


def test_no_annotation_or_credit(tmp_path):
    for name, arm, i in [
        ("unverified", "clean", 0),
        ("pass", "temporary", 0),
        ("contested", "drop", 1),
    ]:
        folder = tmp_path / name
        r = a.case(folder, name, arm, i)
        assert not (folder / "annotation.json").exists()
        assert r["points"] == 0 and not r["counts"]["confirmed"]


def test_scoring_guards():
    ref = a.reference("pass")
    e = ref["events"][0]
    bad = dict(e, player_id="A#9")
    duplicate = dict(e, event_id="D")
    counts = a.score([bad, duplicate], ref)["counts"]
    assert counts["wrong_actor"] == 1 and counts["extra_confirmed"] == 1
    assert a.score([], ref)["counts"]["missed"] == 1
    assert a.score([e], ref) == a.score([e], ref)
    assert a.score([dict(e, status="REVIEW")], ref)["counts"]["review"] == 1


def test_wrong_box_actor_and_review_credit():
    label = a.reference("pass")["events"][0]
    entry = {
        "event_id": "E",
        "team": "A",
        "stat": "passes_received",
        "player_id": "A#9",
        "value": 1,
    }
    assert a.invalid_credits([entry], {"E": label}) == 1
    entry["player_id"] = "A#2"
    assert a.invalid_credits([entry], {"E": label}) == 0
    assert a.invalid_credits([entry], {}) == 1
    assert a.invalid_credits([entry, entry], {"E": label}) == 1
