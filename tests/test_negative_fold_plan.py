import copy
import pytest
from evaluation.hard_negative_queue import overlay, queue_digest
from evaluation.negative_fold_plan import build_plan


def fixture():
    groups=["g0","g1","g2"]
    items=[dict(row=i,source=g,array_sha256=f"{i:064x}",state="visible",sha256=f"{i+10:064x}") for i,g in enumerate(groups)]
    q=[dict(row=i+3,source=g,array_sha256=f"{i+3:064x}",xy=[0,0],kind="hard",score=.4) for i,g in enumerate(groups)]
    q.append(dict(row=6,source="g0",array_sha256="6"*64,xy=[0,0],kind="background",score=None))
    review=dict(queue_sha256=queue_digest(q),reviewer="human",decisions={"0":"verified_absent","1":"verified_absent","2":"visible_ball","3":"uncertain"})
    m=dict(items=items,excluded={str(x["row"]):"unverified_absence" for x in q},duplicate_pairs=[],
           split_plan=dict(development=groups,test=["held"],folds=[
               dict(train=[x for x in groups if x!=g],validation=[g]) for g in groups]))
    return m,q,review,overlay(q,review)


def test_same_validation_source_group_no_hidden_labels():
    m,q,r,o=fixture();p=build_plan(m,q,r,o)
    assert len(p["new_patches"])==2
    assert {x["queue_index"] for x in p["new_patches"]}=={0,1}
    for fold in p["folds"]:
        assert set(fold["old_train"]).isdisjoint(fold["old_validation"])
        assert set(fold["new_train"]).isdisjoint(fold["new_validation"])
        assert set(fold["control_train"])==set(fold["old_train"])
    assert p["status"]=="PLAN_ONLY"


@pytest.mark.parametrize("change",["held","source_duplicated","old_row","old_hash","not_absence","wrong_fold","cross_game_near","fake_overlay"])
def test_fail_closed(change):
    m,q,r,o=fixture()
    if change=="held":q[0]["source"]="held"
    elif change=="source_duplicated":m["split_plan"]["test"]=["g0"]
    elif change=="old_row":q[0]["row"]=0
    elif change=="old_hash":q[0]["array_sha256"]=m["items"][0]["array_sha256"]
    elif change=="not_absence":m["excluded"]["3"]="uncertain"
    elif change=="wrong_fold":m["split_plan"]["folds"][0]["train"].append("g0")
    elif change=="cross_game_near":m["duplicate_pairs"]=[[3,1,"near"]]
    elif change=="fake_overlay":o["negatives"].pop()
    if change not in ("fake_overlay",):
        r["queue_sha256"]=queue_digest(q)
        o=overlay(q,r)
    with pytest.raises(ValueError):build_plan(m,q,r,o)


def test_same_game_near_is_reported_not_dropped():
    m,q,r,o=fixture();m["duplicate_pairs"]=[[0,3,"near"]]
    p=build_plan(m,q,r,o)
    assert p["near_pairs"]["new_old"]==1
    assert len(p["new_patches"])==2
