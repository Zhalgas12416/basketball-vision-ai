import copy
import pytest

from evaluation.identity_panel import select_panel, score_panel, panel_digest, validate_number


def rows():
    out = []
    for i, team in enumerate(("A", "B")):
        for j, h in enumerate((120, 180, 240)):
            for k in range(3):
                tid = f"{team}-{j}-{k}"
                for f in range(16):
                    out.append(dict(clip_id="dev", temp_track_id=tid,
                                    frame_id=f, timestamp_s=f/30,
                                    box=[100, 100, 150, 100+h],
                                    active=True, calibration=False, prior_team=team,
                                    number_read="99", reader_method="dark"))
    return out


def test_select_is_deterministic_and_blind():
    r = rows()
    a = select_panel(r, seed=5729, per_stratum=2)
    b = select_panel(list(reversed(r)), seed=5729, per_stratum=2)
    for row in r:
        row.update(number_read=None, reader_method=None)
    assert a == b == select_panel(r, seed=5729, per_stratum=2)
    assert len(a["cases"]) == 12
    assert len({c["track"] for c in a["cases"]}) == 12
    assert all(len(c["crops"]) == 3 for c in a["cases"])
    assert all(v == 2 for v in a["selected_by_stratum"].values())
    for c in a["cases"]:
        ts = sorted(x["timestamp_s"] for x in c["crops"])
        assert all(y-x >= .2-1e-9 for x, y in zip(ts, ts[1:]))


def test_mixed_team_rejected_and_sparse_strata_not_filled():
    r = rows()
    for row in r:
        if row["temp_track_id"] == "A-0-0" and row["frame_id"] == 1:
            row["prior_team"] = "B"
    a = select_panel(r, per_stratum=10)
    assert len(a["cases"]) == 17
    assert a["selected_by_stratum"]["A:<160"] == 2


def test_duplicate_rows_reject():
    r = rows()
    with pytest.raises(ValueError, match="duplicate"):
        select_panel(r + [r[0]])


def fixture():
    p = select_panel(rows(), per_stratum=1)
    labels, baseline, challenger = {}, {}, {}
    for i,c in enumerate(p["cases"]):
        cropids = [x["crop_id"] for x in c["crops"]]
        readable = i < 3
        labels[c["case_id"]] = {"status":"ok", "crops":{
            k: {"state":"readable" if readable else "unreadable",
                "number":"00" if readable else None} for k in cropids}}
        baseline.update({k:None for k in cropids})
        challenger.update({k:"00" if readable else None for k in cropids})
    ref = {"panel_sha256":panel_digest(p), "reviewer":"independent", "cases":labels}
    def pred(x):
        return {"panel_sha256":panel_digest(p), "predictions":x}
    return p, ref, pred(baseline), pred(challenger)


def test_score_correct_and_insufficient_cohort():
    p,ref,b,c = fixture()
    s = score_panel(p, ref, b, c)
    assert s["candidate"]["correct_review"] == 3
    assert s["candidate"]["wrong_review"] == 0
    assert s["candidate"]["unsupported_review"] == 0
    assert s["baseline"]["correct_review"] == 0
    assert s["paired"]["gained_correct"] == 3
    assert s["diagnostic_gate"] is False  # small synthetic fixture is not evidence


def test_unreadable_guess_and_partial_are_not_verified():
    p,ref,b,c = fixture()
    neg = p["cases"][-1]
    for x in neg["crops"]:
        c["predictions"][x["crop_id"]] = "17"
        ref["cases"][neg["case_id"]]["crops"][x["crop_id"]]["state"] = "partial"
    s = score_panel(p,ref,b,c)
    assert s["candidate"]["unsupported_review"] == 1
    assert s["candidate"]["unsupported_crop_outputs"] == 3


def test_conflicting_reads_do_not_create_review():
    p,ref,b,c = fixture()
    case = p["cases"][0]
    c["predictions"][case["crops"][-1]["crop_id"]] = "1"
    s = score_panel(p,ref,b,c)
    assert s["candidate"]["correct_review"] == 2


def test_missing_extra_ids_and_wrong_pin_fail_closed():
    p,ref,b,c = fixture()
    bad = copy.deepcopy(c)
    bad["predictions"].pop(next(iter(bad["predictions"])))
    with pytest.raises(ValueError, match="crop"):
        score_panel(p,ref,b,bad)
    bad = copy.deepcopy(ref)
    bad["panel_sha256"] = "0"*64
    with pytest.raises(ValueError, match="pin"):
        score_panel(p,bad,b,c)


@pytest.mark.parametrize("value", [0, "100", " 9", "9 ", "01", "A", "", True])
def test_invalid_jersey(value):
    with pytest.raises(ValueError):
        validate_number(value)


def test_invalid_track_excluded_and_reported():
    p,ref,b,c = fixture()
    first = p["cases"][0]
    ref["cases"][first["case_id"]] = {"status":"invalid_track", "reason":"identity switch"}
    s = score_panel(p,ref,b,c)
    assert s["excluded_invalid_track"] == 1
    assert s["candidate"]["correct_review"] == 2


def test_panel_gate_requires_enough_multicrop_evidence_and_guardrails():
    p,ref,b,c = fixture()
    # Use independent synthetic keys: 30 readable and 30 negatives.
    prototype = p["cases"][0]
    p["cases"] = []
    ref["cases"], b["predictions"], c["predictions"] = {}, {}, {}
    for n in range(60):
        case = copy.deepcopy(prototype)
        case["case_id"] = f"synthetic-{n}"
        for j,crop in enumerate(case["crops"]):
            crop["crop_id"] = f"synthetic-{n}:{j}"
        p["cases"].append(case)
        ids = [x["crop_id"] for x in case["crops"]]
        ref["cases"][case["case_id"]] = {"status":"ok","crops":{
            x:{"state":"readable" if n<30 else "unreadable",
               "number":"7" if n<30 else None} for x in ids}}
        b["predictions"].update({x:None for x in ids})
        c["predictions"].update({x:"7" if n<6 else None for x in ids})
    for data in (ref,b,c):
        data["panel_sha256"] = panel_digest(p)
    assert score_panel(p,ref,b,c)["diagnostic_gate"]
    for crop in p["cases"][59]["crops"]:
        c["predictions"][crop["crop_id"]] = "8"
    assert not score_panel(p,ref,b,c)["diagnostic_gate"]


def test_reference_draft_is_rejected_even_if_complete():
    p,ref,b,c = fixture()
    ref["draft"] = True
    with pytest.raises(ValueError, match="draft"):
        score_panel(p,ref,b,c)
