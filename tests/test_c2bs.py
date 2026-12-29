import copy
import json
from pathlib import Path
import pytest
from evaluation.c2bs import replay, geometry, run

SHA = "a" * 64
META = dict(source_sha=SHA, clip_id="game", camera_id="camera", raster=[100,100])
G = dict(META, fixed_camera=True, reference_sha="b"*64,
         polygon=[[0,5],[100,5],[100,100],[0,100]], far_edge=[[0,5],[100,5]])
BOX = [[30,0,40,10],.6]
FAR = [[30,0,40,10],.6]
INSIDE = [[80,50,90,60],.7]

def cache(ids, boxes=(FAR,INSIDE)):
    return dict(META, rows=[dict(n=i,t=i*2,boxes=copy.deepcopy(list(boxes))) for i in ids])

def test_exact_replay():
    c=cache(range(10))
    r=replay(G,c,c,"in_sample")
    assert all(row["court"]==[0,1] and row["static"]==[1] for row in r["rows"])
    assert r["rows"][0]["reasons"]==["static_far_sideline","kept"]

def test_transfer_and_short_context():
    c=cache(range(10))
    t=cache([12])
    assert replay(G,c,t,"temporal_transfer")["rows"][0]["static"]==[1]
    assert replay(G,cache(range(9)),t,"temporal_transfer")["rows"][0]["static"]==[0,1]
    c=cache(range(10))
    for i,row in enumerate(c["rows"]): row["t"]=i
    assert replay(G,c,t,"temporal_transfer")["rows"][0]["static"]==[0,1]
    for i,row in enumerate(c["rows"]): row["t"]=i*12/9
    assert replay(G,c,t,"temporal_transfer")["rows"][0]["static"]==[1]

@pytest.mark.parametrize("patch",[
    {"polygon":[[0,0],[100,100],[100,0],[0,100]]},
    {"polygon":[[0,0],[50,0],[100,0],[0,0]]},
    {"polygon":[[0,0],[100,0],[50,40],[100,100],[0,100]]},
    {"far_edge":[[0,0],[100,100]]},
    {"fixed_camera":False},{"reference_sha":"not-a-digest"},{"raster":[100,0]},
])
def test_invalid_geometry(patch):
    with pytest.raises(ValueError): geometry(dict(G,**patch))

@pytest.mark.parametrize("patch",[{"source_sha":"c"*64},{"camera_id":"other"},{"clip_id":"other"},{"raster":[200,100]}])
def test_mismatch(patch):
    with pytest.raises(ValueError): replay(G,cache(range(10)),dict(cache([12]),**patch),"temporal_transfer")

def test_leakage():
    with pytest.raises(ValueError): replay(G,cache(range(10)),cache([9,10]),"temporal_transfer")
    with pytest.raises(ValueError): replay(G,cache(range(10)),cache([12]),"in_sample")

@pytest.mark.parametrize("modify",[
    lambda c:c["rows"].append(c["rows"][-1]),
    lambda c:c["rows"][1].update(t=-1),
    lambda c:c["rows"][1].update(n=-1),
    lambda c:c["rows"][1].update(boxes=[[[0,0,0,1],.5]]),
    lambda c:c["rows"][1].update(boxes=[[[0,0,10,10],float("nan")]]),
])
def test_bad_cache(modify):
    c=cache(range(10)); modify(c)
    with pytest.raises(ValueError): replay(G,c,cache([12]),"temporal_transfer")

def test_tilted_far_and_reversed_edge():
    g=dict(G,polygon=[[0,10],[100,50],[100,100],[0,100]],far_edge=[[100,50],[0,10]])
    # Rightmost foot at y=44 is near its own local far edge, not horizontal y=10.
    box=[[85,30,95,44],.5]
    r=replay(g,cache(range(10),[box]),cache([12],[box]),"temporal_transfer")
    assert r["rows"][0]["court"]==[0]
    assert r["rows"][0]["static"]==[]
    assert r["rows"][0]["reasons"]==["static_far_sideline"]

def test_outside_and_no_context_support():
    g=dict(G,polygon=[[10,10],[90,10],[90,90],[10,90]],far_edge=[[10,10],[90,10]])
    inside=[[30,5,40,15],.5]; outside=[[0,0,4,4],.5]
    r=replay(g,cache(range(10),[]),cache([12],[inside,outside]),"temporal_transfer")
    assert r["rows"][0]["court"]==[0] and r["rows"][0]["static"]==[0]
    assert r["rows"][0]["reasons"]==["kept","court_outside"]

def test_cli_binding_and_no_overwrite(tmp_path):
    files=[tmp_path/name for name in ("g.json","c.json","t.json")]
    for path,obj in zip(files,[G,cache(range(10)),cache([12])]):
        path.write_text(json.dumps(obj))
    out=tmp_path/"out.json"; run(*files,out,"temporal_transfer")
    result=json.loads(out.read_text())
    assert len(result["input_sha256"]["geometry"])==64
    assert result["rows"][0]["static"]==[1]
    with pytest.raises(FileExistsError): run(*files,out,"temporal_transfer")


def test_pinned_previous_replay():
    """Opt-in regression with the already sealed C2BL/BN/BO caches; no capture."""
    import hashlib
    import os
    base=os.environ.get("C2BS_REPLAY_ROOT")
    if not base:
        pytest.skip("Optional local sealed cache root not supplied")
    base=Path(base)
    def checked(rel,pin):
        raw=(base/rel).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==pin
        return json.loads(raw)
    bl=checked("c2bl/runs/c2bl/predictions.json","ed26e63d9c7b7137e0fa468da3fc3abd3f75d597bf6ffa0ef4590a17efe225fe")
    bn=checked("c2bn/runs/c2bn/predictions.json","a80b2dc190e84cc0cc3df0881f6e16494158c23ba4286a4ca4e541b1ff8ec95c")
    bo=checked("c2bo/runs/c2bo/predictions.json","a6797a81ecea29fe98b6c3add90720023388e8851edfed103f03a5fae02777a5")["rows"]
    meta=dict(source_sha="cac337bf8526cba201651ac55f72b61226b5732c649f568461c77d446202eba4",
              clip_id="P3_fisheye_90-120",camera_id="TeamTrack:P3_fisheye",raster=[6242,1080])
    corners=[[x*6242/1920,y*1080/332] for x,y in [(25,292),(700,69),(1234,69),(1918,301)]]
    g=dict(meta,fixed_camera=True,reference_sha="14934149fa57b15c33d19105ea7a3632c4c2dcb00f88dd92020cf2bbf7c1dbc3",
           polygon=corners,far_edge=corners[1:3])
    c=dict(meta,rows=[dict(n=r["n"],t=(r["n"]-1)/30,boxes=r["boxes"][:r["original"]]) for r in bl])
    t=dict(meta,rows=[dict(n=r["n"],t=(r["n"]-1)/30,boxes=r["boxes"]) for r in bo])
    same=replay(g,c,c,"in_sample")["rows"]
    held=replay(g,c,t,"temporal_transfer")["rows"]
    assert len(same)==25 and len(held)==24
    for r,old in zip(same,bn,strict=True):
        assert (r["n"],r["court"],r["static"])==(old["n"],old["before"],old["after"])
    for r,old in zip(held,bo,strict=True):
        assert (r["n"],r["court"],r["static"])==(old["n"],old["court"],old["static"])
    assert sum(len(r["court"]) for r in same)==437
    assert sum(len(r["static"]) for r in same)==310
    assert sum(len(r["court"]) for r in held)==418
    assert sum(len(r["static"]) for r in held)==296
