import json
from hashlib import sha256
from pathlib import Path

import pytest
from PIL import Image

from evaluation.hard_negative_queue import queue_digest, file_sha, overlay
from evaluation.hard_negative_studio import ReviewStore


def fixture(tmp_path):
    q=[{"array_sha256":f"{i+1:064x}","xy":[0,0]} for i in range(3)]
    (tmp_path/"queue.json").write_text(json.dumps(q))
    patches={}
    for i in range(3):
        p=tmp_path/f"patch-{i:03d}.png"
        Image.new("RGB",(640,640),(i,0,0)).save(p)
        patches[p.name]=file_sha(p)
    receipt={"queue_sha256":queue_digest(q),"patch_sha256":patches}
    (tmp_path/"receipt.json").write_text(json.dumps(receipt))
    return q,queue_digest(q),file_sha(tmp_path/"receipt.json")


def test_decisions_resume_and_final_overlay(tmp_path):
    q,pin,rec=fixture(tmp_path)
    s=ReviewStore(tmp_path,pin,rec)
    assert s.pending()==0 and not s.final
    s.decide(0,"verified_absent","human")
    s.decide(1,"visible_ball","human")
    s=ReviewStore(tmp_path,pin,rec)
    assert s.pending()==2 and s.reviewer=="human"
    with pytest.raises(ValueError,match="Complete"):
        s.finalize()
    s.decide(2,"uncertain","human")
    final=s.finalize()
    d=json.loads(final.read_text())
    assert "draft" not in d
    assert len(overlay(q,d)["negatives"])==1
    assert ReviewStore(tmp_path,pin,rec).final
    with pytest.raises(ValueError,match="Final"):
        s.decide(1,"verified_absent","human")


def test_undo_only_session(tmp_path):
    _,pin,rec=fixture(tmp_path)
    s=ReviewStore(tmp_path,pin,rec)
    s.decide(0,"uncertain","h")
    s.decide(0,"verified_absent","h")
    assert s.undo()==0 and s.decisions["0"]=="uncertain"
    assert s.undo()==0 and not s.decisions
    assert s.undo() is None


def test_reviewer_and_invalid_decisions(tmp_path):
    _,pin,rec=fixture(tmp_path)
    s=ReviewStore(tmp_path,pin,rec)
    for i,v,h in [(0,"uncertain",""),(0,"fake","h"),(99,"uncertain","h")]:
        with pytest.raises(ValueError):
            s.decide(i,v,h)
    s.decide(0,"uncertain","h")
    with pytest.raises(ValueError,match="Reviewer"):
        s.decide(1,"uncertain","other")


def test_queue_receipt_and_patch_fail_closed(tmp_path):
    _,pin,rec=fixture(tmp_path)
    with pytest.raises(ValueError,match="Queue"):
        ReviewStore(tmp_path,"0"*64,rec)
    with pytest.raises(ValueError,match="Receipt"):
        ReviewStore(tmp_path,pin,"0"*64)
    (tmp_path/"patch-000.png").write_bytes(b"changed")
    with pytest.raises(ValueError,match="Patch"):
        ReviewStore(tmp_path,pin,rec)


def test_concurrent_draft_and_wrong_pin(tmp_path):
    _,pin,rec=fixture(tmp_path)
    a=ReviewStore(tmp_path,pin,rec)
    b=ReviewStore(tmp_path,pin,rec)
    a.decide(0,"uncertain","h")
    with pytest.raises(ValueError,match="changed"):
        b.decide(1,"uncertain","h")
    d=json.loads(a.draft_path.read_text())
    d["queue_sha256"]="0"*64
    a.draft_path.write_text(json.dumps(d))
    with pytest.raises(ValueError,match="queue"):
        ReviewStore(tmp_path,pin,rec)


def test_tampered_receipt_path_and_non_native_patch(tmp_path):
    _,pin,_=fixture(tmp_path)
    p=tmp_path/"receipt.json"
    d=json.loads(p.read_text())
    d["patch_sha256"]["../evil.png"]=d["patch_sha256"].pop("patch-000.png")
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match="Patch"):
        ReviewStore(tmp_path,pin)
    _,pin,_=fixture(tmp_path)
    d=json.loads(p.read_text())
    image=tmp_path/"patch-000.png"
    Image.new("RGB",(320,320)).save(image)
    d["patch_sha256"][image.name]=file_sha(image)
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match="native"):
        ReviewStore(tmp_path,pin)


def test_studio_ui_synthetic_roundtrip(tmp_path):
    import tkinter as tk
    from evaluation.annotation_studio import Studio
    q,pin,rec=fixture(tmp_path)
    try:
        root=tk.Tk()
    except tk.TclError:
        pytest.skip("Desktop display unavailable")
    root.withdraw()
    studio=Studio(root)
    try:
        from evaluation.hard_negative_studio import HardNegativeReview
        view=HardNegativeReview(studio,tmp_path,pin,rec)
        root.update()
        view.name.insert(0,"test reviewer")
        view.decide("verified_absent")
        assert view.i==1
        view.decide("visible_ball")
        view.undo()
        assert view.i==1
        view.decide("uncertain")
        view.decide("visible_ball")
        assert view.store.pending() is None
        # Finalize via the actual store, without the modal completion dialog.
        path=view.store.finalize()
        view.draw()
        assert len(overlay(q,json.loads(path.read_text()))["negatives"])==1
        assert all(b.cget("state")=="disabled" for b in view.actions)
    finally:
        studio.close()
