"""Scoring only. Rows are frame-local one-to-one matches plus misses and extras."""
from collections import Counter, defaultdict
from statistics import mean
import numpy as np

from adapters.player_motion import assignment
from adapters.player_recovery import iou
from identification.team_metrics import evaluate, TEAMS


def ratio(n,d):
    return n/d if d else None


def match(refs, preds, threshold=.5):
    costs = [[1-iou(a["box"], b["box"]) for b in preds] for a in refs]
    links = dict(assignment(costs,1-threshold))
    used = set(links.values())
    for i,r in enumerate(refs):
        j = links.get(i)
        yield r, preds[j] if j is not None else None, 1-costs[i][j] if j is not None else None
    for j,p in enumerate(preds):
        if j not in used:
            yield None,p,None


def reason(truth, team, detail):
    if truth is None:
        return "unmatched_prediction"
    if truth == "UNKNOWN":
        return "excluded_reference"
    if truth == "NONPLAYER":
        return "nonplayer_assigned" if team in TEAMS else "nonplayer_unassigned"
    if team == "MISSING":
        return "no_matched_track"
    if team in TEAMS:
        return "correct" if truth == team else "wrong_team"
    if team == "UNKNOWN":
        return detail or "no_evidence"
    return "active_rejection" if team == "NONPLAYER" else "ambiguous"


def grouped(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    return groups


def metrics(rows):
    players = [r for r in rows if r["truth"] in TEAMS]
    matched = [r for r in players if r["team"]!="MISSING"]
    scored = [r for r in rows if r["team"]!="MISSING"]
    result = evaluate(scored)
    assigned = result["assigned"]
    correct = result["correct"]
    best = sum(max(m["correct"],m["wrong"]) for m in result["per_clip"].values())
    non = [r for r in scored if r["truth"]=="NONPLAYER"]
    n = len(players)
    m = len(matched)
    result.update(players=n,matched=m,misses=n-m,tracks_emitted=len(scored),
                  detection_recall=ratio(m,n),player_yield=ratio(m,len(scored)),
                  known_person_precision=ratio(m,m+len(non)),
                  mean_iou=mean(r["iou"] for r in matched) if m else None,
                  end_to_end=ratio(correct,n),aligned_correct=best,
                  aligned_accuracy=ratio(best,m),aligned_end_to_end=ratio(best,n),
                  false_acceptance=ratio(sum(r["active"] is True for r in non),len(non)),
                  false_rejection=ratio(sum(r["active"] is False for r in matched),m),
                  losses=dict(Counter(r["failure"] for r in players)),
                  states=dict(Counter(r["team"] for r in matched)),
                  unmatched_predictions=sum(r["truth"] is None for r in rows),
                  excluded=sum(r["truth"]=="UNKNOWN" for r in rows),
                  unassigned=m-assigned)
    # Resample entire recordings, never individual detections.
    blocks = list(grouped(players,"clip_id").values())
    if len(blocks)>=5:
        totals = np.array([[sum(r["truth"]==r["team"] for r in b),
                            sum(r["team"]!="MISSING" for r in b),len(b)] for b in blocks])
        idx = np.random.default_rng(0).integers(len(blocks),size=(3000,len(blocks)))
        a,b,c = totals[idx].sum(axis=1).T
        result["game_bootstrap95"] = dict(games=len(blocks),
            end_to_end=np.quantile(a/c,[.025,.975]).tolist(),
            accuracy=np.quantile(a[b>0]/b[b>0],[.025,.975]).tolist() if b.any() else None)
    return result


def agreement(refs, second):
    if not second or not set(second)<=set(refs):
        raise ValueError("Invalid audit coverage")
    audit = {}
    for clip in sorted({key[0] for key in second}):
        pairs = [(a,b,q) for k in second if k[0]==clip
                 for a,b,q in match(refs[k],second[k])]
        both = [(a["truth"],b["truth"],q) for a,b,q in pairs if a and b]
        teams = [(a,b) for a,b,_ in both if a in TEAMS and b in TEAMS]
        same = sum(a==b for a,b in teams)
        audit[clip] = dict(first=sum(bool(a) for a,_,_ in pairs),
                           second=sum(bool(b) for _,b,_ in pairs),matched=len(both),
                           mean_iou=mean(q for _,_,q in both) if both else None,
                           comparable=len(teams),agree=same,
                           role_conflicts=sum((a=="NONPLAYER")!=(b=="NONPLAYER") for a,b,_ in both),
                           fixed=ratio(same,len(teams)),
                           aligned=ratio(max(same,len(teams)-same),len(teams)))
    return audit
