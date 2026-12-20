"""Deterministic synthetic failure probes. No real labels or media required."""
import cv2
import numpy as np

from configs.team_classification import CANDIDATE
from identification.team_metrics import evaluate
from identification.team_prototypes import classify
from identification.uniform_features import extract, swatch


def scene(case):
    rng = np.random.default_rng(22)
    box = (0,0,56,120)
    colors = [(16,55,48),(30,87,193),(137,137,137),(16,55,48)]
    if case == "similar":
        colors[1] = (17,56,49)
    for f in range(10):
        for i in range(10 if case=="official_mascot" else 8):
            team = i//4 if i<8 else i-6
            index = 1-team if case=="wrong_start" and f==2 else team
            rgb = np.full((120,56,3),(206,181,148),np.uint8)
            rgb[10:85,8:48] = colors[index]
            rgb = np.clip(rgb.astype(float)+rng.normal(0,3,rgb.shape),0,255).astype(np.uint8)
            if f>=2:
                if case=="exposure":
                    rgb = cv2.convertScaleAbs(rgb,alpha=1.65)
                elif case=="hue":
                    hsv = cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
                    hsv[:,:,0] = (hsv[:,:,0]+22)%180
                    rgb = cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB)
                elif case=="blur":
                    rgb = cv2.filter2D(rgb,-1,np.ones((1,45))/45)
                elif case=="occlusion" and f in (4,5):
                    rgb[:, :33] = (158,112,84)
                elif case=="background":
                    rgb[:, :25] = (206,181,148)
            vectors = {(k,"hsv"):extract(rgb,box,region=k) for k in ("adaptive","skin")}
            yield dict(clip_id="sim",frame_id=f, timestamp_s=f*.2, box=box,
                       temp_track_id=str(i+20*(case=="id_change" and f>=5)), subject=str(i),
                       calibration=f<2, truth="AB"[team] if i<8 else "NONPLAYER",
                       active=True, active_score=1., active_reason="synthetic",
                       rgb=swatch(rgb,box), vectors=vectors)


def stresses():
    results = {}
    for case in ("clean","similar","hue","exposure","blur","occlusion","background",
                 "wrong_start","id_change","official_mascot"):
        rows = list(scene(case))
        results[case] = {}
        for region in ("adaptive","skin"):
            result = classify(rows,**dict(CANDIDATE,region=region))
            results[case][region] = evaluate(r for r in result if not r["calibration"])
    return results
