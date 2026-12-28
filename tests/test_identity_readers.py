from PIL import Image
from pathlib import Path
import pytest

from evaluation.identity_panel import panel_digest
from evaluation.identity_review import file_sha
from evaluation.identity_readers import run_predictions, guarded_template_read, torso_patch


def fixture(tmp_path):
    p={"cases":[{"case_id":"s","crops":[{"crop_id":"s:0"},{"crop_id":"s:1"},{"crop_id":"s:2"}]}]}
    files={}
    for n in range(3):
        f=f"crop-{n:04d}.png"
        Image.new("RGB",(100,200),(n*20,0,0)).save(tmp_path/f)
        files[f"s:{n}"]=f
    receipt={"panel_sha256":panel_digest(p),"crop_count":3,"files":files,
             "crop_sha256":{k:file_sha(tmp_path/v) for k,v in files.items()}}
    return p,receipt


def test_fixed_predictions_and_batch_size(tmp_path):
    p,r=fixture(tmp_path)
    calls=[]
    def fake(patches):
        calls.append(len(patches))
        return ["12"]*len(patches)
    result=run_predictions(p,r,tmp_path,fake,batch_size=2)
    assert calls==[2,1]
    assert set(result["predictions"].values())=={"12"}
    assert result["returned"]==3


def test_invalid_raw_output_is_logged_and_abstains(tmp_path):
    p,r=fixture(tmp_path)
    result=run_predictions(p,r,tmp_path,lambda patches:["01"]*len(patches))
    assert result["invalid_outputs"]==3
    assert all(v is None for v in result["predictions"].values())
    assert set(result["raw_outputs"].values())=={"01"}


def test_image_integrity_checked_before_reader(tmp_path):
    p,r=fixture(tmp_path)
    Image.new("RGB",(100,200),"blue").save(tmp_path/r["files"]["s:2"])
    def never(_):
        pytest.fail("reader called before preflight")
    with pytest.raises(ValueError,match="hash"):
        run_predictions(p,r,tmp_path,never)


def test_receipt_path_escape_rejected(tmp_path):
    p,r=fixture(tmp_path)
    r["files"]["s:0"]="../outside.png"
    with pytest.raises(ValueError,match="file"):
        run_predictions(p,r,tmp_path,lambda x:[])


def test_no_excessive_batch(tmp_path):
    p,r=fixture(tmp_path)
    with pytest.raises(ValueError,match="batch"):
        run_predictions(p,r,tmp_path,lambda x:[],batch_size=3)


def test_old_dark_reader_precedes_light():
    im=Image.new("RGB",(100,200),"navy")
    def dark(_):return {"number":"00"}
    def light(_):pytest.fail("light reader used after dark returned number")
    assert guarded_template_read(im,dark,light)=="00"
    assert guarded_template_read(im,lambda x:{"number":None},lambda x:("8",.9,.1))=="8"


def test_native_torso_roi():
    im=Image.new("RGB",(100,200),"navy")
    assert torso_patch(im).size==(100,60)
    assert torso_patch(Image.new("RGB",(10,20))) is None
