from pathlib import Path
from PIL import Image
import pytest

from adapters.video import VideoFrame
from evaluation.identity_review import extract_crops, make_review_html, verify_pin
from evaluation.identity_panel import panel_digest


def panel():
    return {"cases":[{"case_id":"abc","crops":[
        {"crop_id":"abc:0","frame_id":10,"timestamp_s":1.0,"box":[-2,2,12,20]},
        {"crop_id":"abc:1","frame_id":11,"timestamp_s":1.1,"box":[1,1,20,15]},
    ]}]}


def frames():
    return [VideoFrame(10,1.,Image.new("RGB",(30,30),"red")),
            VideoFrame(11,1.1,Image.new("RGB",(30,30),"blue"))]


def test_extract_reuses_exact_native_bbox_and_clamps(tmp_path):
    p=panel()
    files=extract_crops(p,frames(),tmp_path)
    assert set(files)=={"abc:0","abc:1"}
    with Image.open(tmp_path/files["abc:0"]) as image:
        assert image.size==(12,18)
        assert image.getpixel((0,0))==(255,0,0)
    with Image.open(tmp_path/files["abc:1"]) as image:
        assert image.size==(19,14)


def test_wrong_clock_fails(tmp_path):
    f=frames()
    f[0]=VideoFrame(10,1.01,f[0].image)
    with pytest.raises(ValueError,match="timestamp"):
        extract_crops(panel(),f,tmp_path)


def test_missing_frame_fails(tmp_path):
    with pytest.raises(ValueError,match="missing"):
        extract_crops(panel(),frames()[:1],tmp_path)


def test_duplicate_crop_id_fails(tmp_path):
    p=panel()
    p["cases"][0]["crops"][1]["crop_id"]="abc:0"
    with pytest.raises(ValueError,match="duplicate"):
        extract_crops(p,frames(),tmp_path)


def test_html_is_local_only_and_does_not_expose_model_outputs():
    p=panel()
    p["cases"][0]["ignored_prediction"]="42"
    text=make_review_html(p,{"abc:0":"crop-0000.png","abc:1":"crop-0001.png"})
    assert panel_digest(p) in text
    assert "crop-0000.png" in text and "crop-0001.png" in text
    assert "ignored_prediction" not in text
    assert "https://" not in text and "fetch(" not in text
    assert "invalid_track" in text and "partial" in text


def test_pin_is_required_and_exact():
    p=panel()
    verify_pin(p,panel_digest(p))
    with pytest.raises(ValueError,match="pin"):
        verify_pin(p,"0"*64)
