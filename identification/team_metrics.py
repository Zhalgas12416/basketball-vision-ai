"""Team evaluation for clip-aligned labels. Unlabelled people never become negatives."""
from collections import Counter, defaultdict
from math import log
from statistics import mean

import numpy as np


TEAMS = ("A", "B")
STATES = (*TEAMS, "UNKNOWN", "AMBIGUOUS", "NONPLAYER")


def _ratio(n, d):
    return n / d if d else None


def _classification(rows):
    matrix = {t: dict.fromkeys(STATES, 0) for t in (*TEAMS, "NONPLAYER")}
    for r in rows:
        if r.get("truth") in matrix:
            matrix[r["truth"]][r["team"]] += 1
    support = {t: sum(matrix[t].values()) for t in TEAMS}
    predicted = {t: sum(matrix[k][t] for k in TEAMS) for t in TEAMS}
    n, assigned = sum(support.values()), sum(predicted.values())
    correct = sum(matrix[t][t] for t in TEAMS)
    classes = {}
    for t in TEAMS:
        tp = matrix[t][t]
        classes[t] = dict(support=support[t], precision=_ratio(tp, predicted[t]),
                          recall=_ratio(tp, support[t]),
                          f1=_ratio(2*tp, support[t]+predicted[t]))
    f1 = [classes[t]["f1"] for t in TEAMS if classes[t]["f1"] is not None]
    return dict(labelled=n, correct=correct, assigned=assigned, wrong=assigned-correct,
                accuracy=_ratio(correct, n), coverage=_ratio(assigned, n),
                precision=_ratio(correct, assigned), macro_f1=mean(f1) if f1 else None,
                other=sum(matrix["NONPLAYER"].values()),
                other_assigned=sum(matrix["NONPLAYER"][t] for t in TEAMS),
                confusion=matrix, classes=classes)


def _groups(rows, key):
    groups = defaultdict(list)
    for r in rows:
        if r.get(key) not in (None, ""):
            groups[r["clip_id"], r[key]].append(r)
    return groups


def _group_summary(groups):
    votes, delays, recovery = [], [], []
    switches = mixed = unrecovered = fragments = 0
    for segment in groups.values():
        segment.sort(key=lambda r: r["timestamp_s"])
        labels = {r["truth"] for r in segment if r.get("truth") in TEAMS}
        if len(labels) != 1:
            mixed += int(len(labels) > 1)
            continue
        truth = labels.pop()
        counts = Counter(r["team"] for r in segment)
        selected = max(TEAMS, key=counts.__getitem__) if counts["A"] != counts["B"] else "UNKNOWN"
        votes.append(dict(truth=truth, team=selected))
        first = last = wrong_since = None
        gap = False
        for r in segment:
            now = float(r["timestamp_s"])
            if r["team"] not in TEAMS:
                gap = True
                continue
            if last and gap and now-last[0] <= .6+1e-8:
                fragments += 1
            gap = False
            if last and now-last[0] <= .6+1e-8 and last[1] != r["team"]:
                switches += 1
            last = now, r["team"]
            if r["team"] == truth:
                if first is None:
                    first = now
                    delays.append(now-float(segment[0]["timestamp_s"]))
                if wrong_since is not None:
                    recovery.append(now-wrong_since)
                    wrong_since = None
            elif wrong_since is None:
                wrong_since = now
        unrecovered += int(wrong_since is not None)
    return dict(**_classification(votes), mixed_truth_excluded=mixed, switches=switches, fragments=fragments,
                first_correct_s=mean(delays) if delays else None, ever_correct=len(delays),
                recovered=len(recovery), unrecovered=unrecovered,
                recovery_s=mean(recovery) if recovery else None)


def _clustering(matrix):
    """ARI and arithmetic-normalized MI conditional on actual team assignments."""
    cells = [[matrix[i][j] for j in TEAMS] for i in TEAMS]
    a = [sum(row) for row in cells]
    b = [sum(col) for col in zip(*cells)]
    n = sum(a)
    if not all(a):
        return None, None
    pairs = n*(n-1)/2
    same_truth = sum(x*(x-1)/2 for x in a)
    same_pred = sum(x*(x-1)/2 for x in b)
    chance = same_truth * same_pred / pairs
    shared = sum(x*(x-1)/2 for row in cells for x in row)
    denominator = .5*(same_truth+same_pred)-chance
    ari = (shared-chance)/denominator if denominator else 1.
    mi = sum(x/n*log(x*n/(a[i]*b[j])) for i, row in enumerate(cells)
             for j, x in enumerate(row) if x)
    entropy = -sum(x/n*log(x/n) for x in a+b if x)
    return ari, 2*mi/entropy


def _calibration(rows):
    """Reliability of P(A) including uncertain predictions with available probabilities."""
    bins = defaultdict(list)
    loss = 0.
    for r in rows:
        if r.get("p_a") is None:
            continue
        p, target = float(r["p_a"]), int(r["truth"] == "A")
        if not 0 <= p <= 1:
            raise ValueError("Expected finite P(A) in [0,1]")
        loss += (p-target)**2
        bins[min(9, int(p*10))].append((p, target))
    curve, error, n = [], 0., 0
    for i, entries in sorted(bins.items()):
        p, target = map(mean, zip(*entries))
        n += len(entries)
        error += abs(p-target)*len(entries)
        curve.append(dict(lower=i/10, count=len(entries), mean_p_a=p, fraction_a=target))
    return dict(probability_rows=n, brier=_ratio(loss, n), ece=_ratio(error, n), reliability=curve)


def _interval(subjects):
    """Resample clip-local people, keeping all their labelled observations together."""
    if len(subjects) < 8:
        return None
    totals = np.array([(sum(r["truth"] == r["team"] for r in g), len(g))
                       for g in subjects.values()])
    idx = np.random.default_rng(0).integers(len(totals), size=(1000, len(totals)))
    correct, n = totals[idx].sum(axis=1).T
    return dict(subjects=len(subjects), observations=int(totals[:, 1].sum()),
                accuracy=float(totals[:, 0].sum()/totals[:, 1].sum()),
                ci95=np.quantile(correct/n, [.025, .975]).tolist())


def evaluate(rows):
    """Rows are matched observations. Accuracy includes abstentions, precision excludes them.

    Physical and temporary groups use one plurality vote each, with ties unknown.
    Delays cover successful cases only. Switching requires two assigned observations
    within 0.6 seconds. Use independent clip IDs for discontinuous time segments.
    """
    rows = list(rows)
    labelled = [r for r in rows if r.get("truth") in TEAMS]
    subjects = _groups(labelled, "subject")
    physical = _group_summary(subjects)
    track = _group_summary(_groups(labelled, "temp_track_id"))
    result = _classification(rows)
    result["ari"], result["nmi"] = _clustering(result["confusion"])
    per_clip = {}
    by_clip = defaultdict(list)
    for r in rows:
        by_clip[r["clip_id"]].append(r)
    for clip, group in by_clip.items():
        stats = _classification(group)
        stats["ari"], stats["nmi"] = _clustering(stats["confusion"])
        per_clip[str(clip)] = stats
    return dict(**result, **_calibration(labelled), switches=track["switches"],
                track=track, physical=physical, per_clip=per_clip,
                subject_bootstrap=_interval(subjects))
