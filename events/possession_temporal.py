"""Time-aware possession decisions. Predicted positions can only retain an owner."""
from math import exp

import numpy as np

from configs import possession as c
from events.ball_player_association import ranked


def decode(frames, ranks, offline):
    """Sticky HMM with null state, distance likelihood and PTS-dependent survival."""
    ids = [None]+sorted({pid for group in ranks for _, pid, p in group if not p["official"]})
    index = {pid: i for i, pid in enumerate(ids)}
    n = len(ids)
    prob = np.zeros(n)
    prob[0] = 1
    path, back = [], []
    prev = None
    for f, group in zip(frames, ranks, strict=True):
        t = f["timestamp_s"]
        dt = t-prev if prev is not None else .05
        prev = t
        stay = exp(-dt/.28) if dt <= c.MAX_STEP else 0.
        trans = np.eye(n)*stay+(1-stay)/n
        emission = np.ones(n)
        if f["accepted"]:
            emission[:] = .01
            emission[0] = .18
            for distance, pid, p in group:
                if not p["official"]:
                    emission[index[pid]] = max(.01, exp(-.5*(distance/.18)**2))
        scores = prob[:, None]*trans
        back.append(scores.argmax(0))
        prob = (scores.max(0) if offline else scores.sum(0))*emission
        prob /= prob.sum()
        path.append(int(prob.argmax()))
    if offline:
        for j in range(len(path)-2, -1, -1):
            path[j] = back[j+1][path[j+1]]
    return [ids[i] for i in path]


def infer(frames, feature="chest", policy="time", lock=c.LOCK_S, grace=c.GRACE_S):
    if policy == "baseline":
        return [dict(state=f["base"]["state"], controller=f["base"]["controller"],
                     confidence=None, reason="original FSM") for f in frames]
    if feature not in c.FEATURES or policy not in c.POLICIES:
        raise ValueError("Unknown association configuration")
    groups = [ranked(f, feature) for f in frames]
    markov = policy in ("hmm", "viterbi")
    decoded = decode(frames, groups, policy == "viterbi") if markov else [None]*len(frames)
    result = []
    owner = candidate = previous = last = None
    strength = 0.
    for f, group, vote in zip(frames, groups, decoded, strict=True):
        t = f["timestamp_s"]
        if previous is not None and t <= previous:
            raise ValueError("Timestamps must increase")
        if previous is not None and t-previous > c.MAX_STEP:
            owner = candidate = None
        previous = t
        seen = {p["id"] for p in f["people"] if not p["official"]}
        first, pid, best = group[0] if group else (float("inf"), None, {})
        margin = group[1][0]-first if len(group)>1 else 1.
        referee = any(p["official"] and p["chest"] <= c.RADIUS for _, _, p in group)
        radius = c.RELEASE if owner and owner == pid and policy == "asymmetric" else c.RADIUS
        if owner and policy == "dribble" and owner == pid and best.get("dy", 0) > .15:
            if abs(best["dx"]) < .23 and best["dy"] < .65:
                radius = .7
        direct = f["accepted"] and bool(group)
        state, why, score = "MISSING", "no measured support", 0.
        if direct and referee:
            state, why = "EXCLUDED", "official near ball"
            owner = candidate = None
        elif direct and first <= radius and margin < c.MARGIN:
            state, why = "CONTESTED", "ambiguous candidates"
            owner = candidate = None
        elif direct and first <= radius and not best["official"] and (not markov or vote == pid):
            if pid != candidate:
                candidate, start, strength = pid, t, 0.
            if owner != pid:
                owner = None
            evidence = max(.05, 1-first/(2*radius))
            strength = .6*strength+.4*evidence if policy == "decay" else evidence
            enough = strength >= .52 if policy == "decay" else t-start >= lock-1e-8
            if owner or enough:
                owner, last, support = pid, t, strength
                state, why, score = "PLAYER_CONTROL", "renewed" if result and result[-1]["controller"] == pid else "confirmed", strength
            else:
                state, why, score = "PENDING", "collect evidence", strength*.5
        else:
            candidate = None
            if direct:
                state, why = "UNASSIGNED", "outside reach or unsupported"
            if owner:
                age = t-last
                similarity = f.get("patch", {}).get(owner, 0.)
                patch = policy == "patch" and similarity >= c.PATCH_MIN
                flow = policy == "flow" and owner in f.get("flow", {})
                limit = c.PATCH_S if patch or flow else grace
                consistent = not direct or (owner not in seen and first > c.RADIUS and age <= .08)
                if policy == "uncertain":
                    consistent &= bool(group) and best["sigma"] <= c.MAX_SIGMA and pid == owner
                if consistent and age <= limit and (owner in seen or patch or flow or age <= .08):
                    state = "CONTROL_GRACE"
                    why = "optical support" if flow else "appearance retained" if patch else "bounded evidence gap"
                    score = support*2**(-age/c.HALF_LIFE)
                else:
                    why = "expired or contradicted"
                    owner = None
        result.append(dict(state=state, controller=owner, confidence=score, reason=why))
    return result
