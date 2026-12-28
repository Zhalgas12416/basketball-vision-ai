import numpy as np
from evaluation.static_candidate_context import select_neighbors, nearest, static_evidence, register


def test_fixed_neighbor_selection_no_other_clip_or_source():
    rows=[dict(source="s",clip="1",pts=str(t)) for t in (0.,.8,1.,1.25,3.1)]
    rows.append(dict(source="x",clip="1",pts="1.2"))
    rows.append(dict(source="s",clip="2",pts="1.2"))
    assert select_neighbors(rows,2)==[1,3]


def test_nearest_after_camera_translation():
    H=np.array([[1.,0.,10.],[0.,1.,-20.],[0.,0.,1.]])
    assert nearest([[90,120,.4],[100,100,.01]],H,[100,100])==0
    assert nearest([[100,100,.01]],H,[100,100]) is None


def test_persistence_requires_two_sides_and_time():
    assert static_evidence([dict(dt=-.5,distance=3),dict(dt=.5,distance=12)])=="static"
    assert static_evidence([dict(dt=-.5,distance=3),dict(dt=.5,distance=17)])=="not_static"
    assert static_evidence([dict(dt=-.5,distance=3)])=="insufficient"
    assert static_evidence([dict(dt=-.2,distance=3),dict(dt=.2,distance=3)])=="insufficient"
    assert static_evidence([dict(dt=-.5,distance=None),dict(dt=.5,distance=3)])=="insufficient"


def test_registration_synthetic_translation():
    import cv2
    rng=np.random.default_rng(5729)
    a=rng.integers(0,256,(360,640,3),dtype=np.uint8)
    b=cv2.warpAffine(a,np.array([[1.,0.,12.],[0.,1.,-8.]]),(640,360))
    result=register(b,a,[300,180])
    assert result is not None
    H,quality=result
    q=cv2.perspectiveTransform(np.array([[[300.,180.]]],np.float32),H)[0,0]
    assert np.linalg.norm(q-[288,188])<3
    assert quality["inliers"]>=25


def test_patch_persistence_has_no_detector_dependency():
    import cv2
    from evaluation.static_candidate_context import patch_similarity, visual_evidence
    rng=np.random.default_rng(1)
    a=rng.integers(0,256,(200,300,3),dtype=np.uint8)
    b=cv2.warpAffine(a,np.array([[1.,0.,12.],[0.,1.,-8.]]),(300,200))
    H=np.array([[1.,0.,-12.],[0.,1.,8.],[0.,0.,1.]])
    p=patch_similarity(b,a,H,[150,100])
    assert p["ncc"]>.99 and p["shift"]<=1
    rows=[dict(dt=-.5,visual=p,distance=None), dict(dt=.5,visual=p,distance=None)]
    assert visual_evidence(rows)=="static"
    assert visual_evidence([dict(dt=-.5,visual=None),dict(dt=.5,visual=p)])=="insufficient"
    rows[0]["visual"]={"ncc":.4,"shift":1}
    assert visual_evidence(rows)=="not_static"
