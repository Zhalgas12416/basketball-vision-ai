"""One approved fixed .25 player confidence recovery diagnostic on C2AT S1."""
from collections import Counter
from contextlib import chdir
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from evaluation import c2ar as ar, c2as as prev, c2at as gate
from evaluation.team_statistics import match

THRESHOLD = .25
MATCH = .5
ROOT = Path("runs/c2au")
BASE = Path("../c2as/runs/c2as")
MODEL = prev.MODEL
FREEZE = dict(confidence=THRESHOLD, nms=.5, court_margin_m=.5,
              rule="retain court-gated .5 incumbent; append .25<=score<.5 court-valid candidates only if IoU<.5 to every kept box",
              selection_sha=gate.SEL, baseline_sha=gate.PRED,
              calibration_blob=gate.CAL, model_sha=ar.MODEL_SHA256,
              target_tp=540, target_precision=.9, max_lost_original=0)

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def checked_json(path, pin):
    raw = path.read_bytes()
    ar.check(digest(raw) == pin, "Cache hash mismatch")
    return json.loads(raw)

def iou(a, b):
    overlap = max(0, min(a[2], b[2])-max(a[0], b[0]))*max(0, min(a[3], b[3])-max(a[1], b[1]))
    return overlap/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-overlap)

def rescue(h, original, low):
    """Never alter original court-kept boxes; append eligible new candidates in deterministic order."""
    incumbent = [j for j,(box,_) in enumerate(original) if gate.decision(h, box) is not False]
    combined = list(original)
    kept = list(incumbent)
    stats = Counter()
    for box, score in sorted(low, key=lambda p: (-p[1], tuple(p[0]))):
        ar.box(box)
        ar.check(THRESHOLD <= score <= 1, "Unexpected low-pass score")
        if score >= ar.PERSON:
            stats["ignored_high"] += 1
            continue
        stats["low_candidates"] += 1
        if gate.decision(h, box) is not True:
            stats["court_rejected"] += 1
        elif any(iou(box, combined[j][0]) >= MATCH for j in kept):
            stats["overlap_rejected"] += 1
        else:
            kept.append(len(combined))
            combined.append([list(box), score])
            stats["added"] += 1
    return combined, incumbent, kept, stats

def assess(truth, boxes, indices):
    refs = [dict(id=k, box=truth[k][1]) for k in sorted(truth)]
    preds = [dict(id=j, box=boxes[j][0]) for j in indices]
    counts = Counter()
    links = {}
    for ref, pred, _ in match(refs, preds, MATCH):
        counts["fp" if ref is None else "fn" if pred is None else "tp"] += 1
        if ref is not None and pred is not None:
            links[ref["id"]] = pred["id"]
    return counts, links

def rates(c):
    return dict(tp=c["tp"], fp=c["fp"], fn=c["fn"],
                precision=c["tp"]/(c["tp"]+c["fp"]), recall=c["tp"]/(c["tp"]+c["fn"]))

def main():
    from adapters import yolox
    from configs import config
    start = perf_counter()
    ROOT.mkdir(parents=True, exist_ok=True)
    seal = ROOT/"prereg.json"
    output = ROOT/"low_predictions.json"
    report = ROOT/"report.json"
    ar.check(not seal.exists() and not output.exists() and not report.exists(), "Trial already initiated; no rerun")
    sel = checked_json(BASE/"selection.json", gate.SEL)
    old = checked_json(BASE/"predictions.json", gate.PRED)
    ar.check(old["selection"]==gate.SEL and sel["video"]==prev.VIDEO and sel["clip"]==prev.S1, "S1 pin")
    gt=(BASE/Path(prev.S1).name).read_bytes()
    ar.verify_blob(prev.S1, gt)
    truth=ar.parse(gt.decode(), ar.Schema(1,0,"xywh",",",{("-1",)*4:"player"}))
    ids=ar.sample(truth)
    ar.check(ids==tuple(r[0] for r in sel["frames"])==tuple(r[1] for r in old["rows"]), "Sample binding")
    with chdir("../c2at"):
        h, err=gate.calibration()
    baseline=Counter()
    for key,i,preds in old["rows"]:
        ar.check(key==prev.S1, "Clip")
        kept=[j for j,(b,_) in enumerate(preds) if gate.decision(h,b) is not False]
        c,_=assess(truth[i],preds,kept);baseline.update(c)
    ar.check(dict(baseline)==dict(tp=529,fp=18,fn=71), "Court baseline mismatch")
    ar.check((yolox.SHA256, config.PERSON_MIN_SCORE, config.NMS_IOU)==(ar.MODEL_SHA256,.5,.5), "Detector config")
    ar.check(digest(MODEL.read_bytes())==ar.MODEL_SHA256, "Model bytes")
    batch=list(prev.frames(BASE/"basket_S1T1_pre.mp4",ids))
    observed=[[f.frame_id,f.frame_id*800,digest(f.image.tobytes())] for f in batch]
    ar.check(observed==sel["frames"], "Decoded pixels or PTS changed")
    with seal.open("x", encoding="utf8") as f:json.dump(FREEZE, f, sort_keys=True)
    low=[]
    t=perf_counter()
    with patch.object(yolox,"MODEL",MODEL):
        for frame,hits in yolox.detect_frames(batch,prev.S1,person_threshold=THRESHOLD,player_views="full"):
            row=[[list(x.bbox_xyxy),x.confidence] for x in hits if x.label=="player"]
            low.append([prev.S1,frame.frame_id,row])
    seconds=perf_counter()-t
    ar.check(tuple(r[1] for r in low)==ids, "Low-pass order")
    with output.open("x",encoding="utf8") as f:
        json.dump(dict(freeze=FREEZE,rows=low,seconds=seconds),f,allow_nan=False)
    data=json.loads(output.read_bytes())
    ar.check(data["freeze"]==FREEZE and data["rows"]==low, "Cache mismatch")
    totals=Counter();pairs=Counter();stats=Counter();high_equal=0
    for (key,i,original),(k,j,new) in zip(old["rows"],data["rows"],strict=True):
        ar.check((key,i)==(k,j), "Cache alignment")
        high_equal+=int([p for p in new if p[1]>=.5]==original)
        combined, incumbent, kept, st=rescue(h,original,new);stats.update(st)
        b,bl=assess(truth[i],combined,incumbent); a,al=assess(truth[i],combined,kept)
        totals.update(a);pairs.update(gate.paired(bl,al,kept))
    m=rates(totals)
    passed=m["tp"]>=540 and m["precision"]>=.9 and max(pairs["lost_refs"],pairs["lost_detection_matches"])==0
    result=dict(scope="S1 exposed fixed camera 100 frames",freeze=FREEZE,baseline=rates(baseline),
                candidate=m,paired=dict(pairs),additions=dict(stats),identical_high_frames=high_equal,
                inference_s=seconds,total_s=perf_counter()-start,corner_error_m=err,
                selection_sha=gate.SEL,low_prediction_sha=digest(output.read_bytes()),passed=passed)
    with report.open("x",encoding="utf8") as f:json.dump(result,f,sort_keys=True,allow_nan=False)
    print(json.dumps(result,sort_keys=True))

if __name__=="__main__":
    main()
