import json
import numpy as np
import pytest

from evaluation.hard_negative_queue import nominate, crop_origin, extract_patches, make_review_html, digest_bytes


def sample(n,game="A",clip="x",state="absent",uncertain="0"):
    return dict(source=game,clip=clip,frame=str(n),pts=str(n/10),state=state,
                uncertain=uncertain,array_sha256=f"{n:064x}")


def raw(row,score=None):
    return [row["clip"],row["frame"],[None if score is None else [320,320,score]],[]]


def data():
    rows=[sample(0),sample(1),sample(4),sample(8,"B","y"),sample(11,"B","y"),sample(15,"C","z")]
    rs=[raw(r,s) for r,s in zip(rows,[.7,.6,.3,None,None,.9])]
    m={"split_plan":{"development":["A","B"],"test":["C"]},"excluded":{str(i):"unverified_absence" for i in range(5)}}
    return rows,rs,m


def test_no_heldout_and_temporal_spacing():
    rows,rs,m=data()
    q=nominate(rows,rs,m,background_limit=2)
    assert all(x["source"]!="C" for x in q)
    assert {x["row"] for x in q if x["kind"]=="hard"}=={0,2}
    assert q==nominate(rows,rs,m,background_limit=2)
    assert len([x for x in q if x["kind"]=="background"])==2


def test_bad_source_and_uncertain_fail():
    rows,rs,m=data()
    m["excluded"]["5"]="unverified_absence"
    with pytest.raises(ValueError,match="development"):
        nominate(rows,rs,m)
    del m["excluded"]["5"]
    rows[0]["uncertain"]="1"
    with pytest.raises(ValueError,match="absence"):
        nominate(rows,rs,m)


def test_prediction_row_mismatch_fails():
    rows,rs,m=data()
    rs[0][0]="another"
    with pytest.raises(ValueError,match="alignment"):
        nominate(rows,rs,m)


def test_crop_clamps_full_native_resolution():
    assert crop_origin(0,0)==[0,0]
    assert crop_origin(1919,1079)==[1280,440]
    assert crop_origin(960,540)==[640,220]


def test_patch_integrity_and_native_dimensions(tmp_path):
    root=tmp_path/"arrays"; root.mkdir(); (root/"x").mkdir()
    im=np.zeros((1080,1920,3),np.uint8)
    im[1,2]=[12,34,56]
    np.save(root/"x/0.npy",im)
    q=[{"clip":"x","frame":"0","array_sha256":digest_bytes(im),"xy":[0,0]}]
    out=tmp_path/"out";out.mkdir()
    names=extract_patches(q,root,out)
    assert names==["patch-000.png"]
    from PIL import Image
    with Image.open(out/names[0]) as image:
        assert image.size==(640,640) and image.getpixel((2,1))==(56,34,12)
    q[0]["array_sha256"]="0"*64
    with pytest.raises(ValueError,match="hash"):
        extract_patches(q,root,out)


def test_html_does_not_include_predictions_or_source_path():
    q=[{"kind":"hard","score":.99,"array_sha256":"a"*64,"xy":[0,0],"source":"secret"}]
    html=make_review_html(q,["patch-000.png"])
    assert "patch-000.png" in html and "secret" not in html and "0.99" not in html
    assert "https://" not in html and "fetch(" not in html



def test_overlay_only_explicit_verified_absent():
    from evaluation.hard_negative_queue import overlay, queue_digest
    rows,raws,m=data(); q=nominate(rows,raws,m,background_limit=2)
    review={"queue_sha256":queue_digest(q),"reviewer":"human","decisions":{str(i):"uncertain" for i in range(len(q))}}
    review["decisions"]["0"]="verified_absent"
    result=overlay(q,review)
    assert len(result["negatives"])==1
    assert result["negatives"][0]["array_sha256"]==q[0]["array_sha256"]
    review["draft"]=True
    with pytest.raises(ValueError,match="Draft"):
        overlay(q,review)
