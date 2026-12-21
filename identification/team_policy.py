"""Opt-in identity evidence. Reuses original tracks and never consumes reference labels."""
from collections import defaultdict
import numpy as np
from PIL import Image

from configs.team_classification import CANDIDATE
from identification.foreground_features import VARIANTS, extract
from identification.role_classifier import features_for_rows, score_role
from identification.role_forest import forest_score, load_forest
from identification.team_calibration import classify_with_calibration_retry
from identification.robust_team_prototypes import METHODS, discover as supported
from identification.team_prototypes import classify

SPEC = ("adaptive","hsv")


def predict_rows(rows, policy, role_scores=None):
    """List of chronological observations with (3,) features -> team evidence rows."""
    feature, method, gate, cutoff = (policy[k] for k in ("feature","method","gate","role_threshold"))
    if feature not in ("adaptive","skin",*VARIANTS) or method not in ("gmm",*METHODS):
        raise ValueError("Unknown team policy")
    if gate not in ("legacy","role") or not 0<=cutoff<=1:
        raise ValueError("Invalid role policy")
    if gate=="role":
        role_scores=np.asarray(role_scores,float)
        if role_scores.shape!=(len(rows),) or not np.isfinite(role_scores).all() or (role_scores<0).any() or (role_scores>1).any():
            raise ValueError("Expected one valid role score per observation")
    retry = policy.get("retry_calibration", False)
    if retry and (method != "supported_pair" or gate != "role"):
        raise ValueError("Calibration retry requires the role-gated supported-pair policy")
    predict_clip = classify_with_calibration_retry if retry else classify
    groups=defaultdict(list)
    for i,row in enumerate(rows):
        v=row["vectors"][feature,"hsv"]
        active=row["active"] if gate=="legacy" else bool(role_scores[i]>=cutoff)
        groups[row["clip_id"]].append(dict(row,vectors={SPEC:v},active=active,
            original_active=row["active"],
            active_score=row["active_score"] if gate=="legacy" else float(role_scores[i]),
            active_reason=row["active_reason"] if gate=="legacy" else "role_probability"))
    out=[]
    for g in groups.values():
        kw=dict(CANDIDATE,method=method)
        if method in METHODS:
            kw["discover_fn"]=supported
        out.extend(predict_clip(g,**kw))
    return out


def abstain_team_assignments(rows, predictions, scores, cutoff, *, score_field="assignment_role_score",
                             reason="assignment_role_abstention"):
    """Use independent role evidence to abstain after team calibration and voting."""
    cutoff = float(cutoff)
    scores = np.asarray(scores, dtype=float)
    if (not 0 <= cutoff <= 1 or scores.shape != (len(rows),)
            or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any()):
        raise ValueError("Expected a valid assignment cutoff and one role score per track row")

    def key(row):
        return row["clip_id"], row["frame_id"], row["temp_track_id"]

    by_track = {key(row): float(score) for row, score in zip(rows, scores)}
    output = []
    for row in predictions:
        score = by_track[key(row)]
        prediction = dict(row, **{score_field: score})
        if row["team"] in ("A", "B") and score < cutoff:
            prediction.update(team="AMBIGUOUS", p_a=None, confidence=0.,
                              alternative=None, margin=None, reason=reason)
        output.append(prediction)
    return output


def apply_policy(rows, clips, policy, role_model=None, *, assignment_role_gate=None,
                 referee_guard=None, detector_referee_guard=None):
    """Native frames + existing tracking observations + explicit local policy."""
    feature=policy["feature"]
    rows=[dict(r,vectors=dict(r["vectors"])) for r in rows]
    if feature in VARIANTS:
        frames=defaultdict(list)
        for r in rows:
            frames[r["clip_id"],r["frame_id"]].append(r)
        for (c,f),g in frames.items():
            with Image.open(clips[c][f][1]) as src:
                rgb=np.asarray(src.convert("RGB"))
            for r in g:
                r["vectors"][feature,"hsv"]=extract(rgb,r["box"],variant=feature)
    if policy["gate"] == "role" and role_model is None:
        raise ValueError("A locally trained role model is required")
    if referee_guard is not None and detector_referee_guard is not None:
        raise ValueError("Select one referee guard")
    if (referee_guard is not None or detector_referee_guard is not None) and assignment_role_gate is None:
        raise ValueError("The referee guard requires the incumbent assignment role gate")
    role_features = None
    if detector_referee_guard is not None:
        role_features, texture = features_for_rows(rows, clips, include_texture=True)
    elif policy["gate"] == "role" or assignment_role_gate is not None:
        role_features = features_for_rows(rows, clips)
    return apply_prepared_policy(rows, policy, role_model, role_features,
                                 assignment_role_gate=assignment_role_gate,
                                 referee_guard=referee_guard, detector_referee_guard=detector_referee_guard,
                                 texture=texture if detector_referee_guard is not None else None)


def apply_prepared_policy(rows, policy, role_model, role_features, *, assignment_role_gate=None,
                          referee_guard=None, detector_referee_guard=None, texture=None):
    """Score ordered observations with already extracted native features."""
    scores = None
    if policy["gate"] == "role":
        scores = score_role(role_model, role_features)
    predictions = predict_rows(rows, policy, scores)
    if assignment_role_gate is None:
        return predictions
    assignment_scores = score_role(assignment_role_gate["model"], role_features)
    predictions = abstain_team_assignments(rows, predictions, assignment_scores, assignment_role_gate["threshold"])
    if detector_referee_guard is not None:
        forest = load_forest(detector_referee_guard["forest"])
        guard_scores = forest_score(forest, np.c_[role_features, texture])
        cutoff = detector_referee_guard["threshold"]
    elif referee_guard is not None:
        guard_scores = score_role(referee_guard["model"], role_features)
        cutoff = referee_guard["threshold"]
    else:
        return predictions
    return abstain_team_assignments(rows, predictions, guard_scores, cutoff,
                                    score_field="referee_guard_score", reason="referee_guard_abstention")
