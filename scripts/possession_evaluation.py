"""Controller-level scoring. Reference annotations are used only here and in diagnostics."""
from collections import Counter, defaultdict
from itertools import groupby
from math import hypot
from time import perf_counter

import numpy as np

from configs import possession as c
from events.ball_player_association import features
from events.possession_temporal import infer


def match(f, label):
    # Link an independent visual torso point to a box, with a distance limit.
    if label.get("state") != "CONTROL":
        return None
    if "expected" in label:
        return label["expected"]
    candidates = []
    for p in f["people"]:
        if p["official"] or p["team"] and p["team"] != label["team"]:
            continue
        x, y, r, b = p["box"]
        cost = hypot((x+r)/2-float(label["cx"]), y+.36*(b-y)-float(label["cy"]))
        if cost <= .16*float(label["height"]):
            candidates.append((cost, p["id"]))
    candidates.sort()
    if candidates and (len(candidates)==1 or candidates[1][0]-candidates[0][0] > 10):
        return candidates[0][1]


def oracle(frames, labels, mode):
    """Partial oracles. Pose references are approximate, not deployment inputs."""
    rows = []
    for f in frames:
        q = dict(f, people=list(f["people"]))
        label = labels.get(f["frame_id"], {})
        if "ball" in mode and label.get("u"):
            q.update(u=float(label["u"]), v=float(label["v"]), accepted=True,
                     cov_uu=0., cov_vv=0., provenance="REFERENCE")
        if "player" in mode and label.get("state") == "CONTROL":
            pid = match(f, label)
            q["people"] = [p for p in q["people"] if p["id"] != pid]
            x, y, h = [float(label[k]) for k in ("cx", "cy", "height")]
            q["people"].append(dict(id=label["subject"], temp="reference", official=False,
                                    team=label["team"], box=[x-.2*h, y-.36*h, x+.2*h, y+.64*h]))
        rows.append(q)
    return features(rows)


def score(frames, output, labels):
    samples, intervals, bins = [], [], defaultdict(list)
    confusion = Counter()
    previous = None
    seen = {}
    dt = np.diff([f["timestamp_s"] for f in frames])
    for i, (f, row) in enumerate(zip(frames, output, strict=True)):
        fid = f["frame_id"]
        t = f["timestamp_s"]
        label = labels.get(fid, {})
        if label.get("state", "UNKNOWN") == "UNKNOWN":
            previous = None
            seen.clear()
            continue
        truth = label["state"] == "CONTROL"
        ref = match(f, label)
        if ref:
            seen[ref] = label["subject"]
        owner = row["controller"]
        confirmed = row["state"] == "PLAYER_CONTROL"
        correct = bool(owner and truth and (owner == ref or
                       (not ref and row["state"] == "CONTROL_GRACE" and
                        seen.get(owner) == label["subject"])))
        if previous != label["subject"] or not intervals:
            intervals.append([])
        previous = label["subject"]
        sample = dict(fid=fid, time=t, truth=truth, ref=ref, owner=owner, correct=correct,
                      state=row["state"], confirmed=confirmed, label=label["state"],
                      duration=float(dt[i] if i < len(dt) else np.median(dt)),
                      jersey=bool(truth and owner and "#" in label["subject"] and owner == label["subject"]),
                      partial=label.get("visibility") in ("partial", "obscured"))
        intervals[-1].append(sample)
        samples.append(sample)
        confusion[label["state"]+"->"+row["state"]] += 1
        if row["confidence"] is not None:
            value = row["confidence"]
            bins[min(int(value*5), 4)].append((value, int(truth)))
    n = len(samples)
    pos = sum(x["truth"] for x in samples)
    tp = sum(x["truth"] and x["confirmed"] for x in samples)
    fp = sum(not x["truth"] and x["confirmed"] for x in samples)
    exact = sum(x["correct"] and x["confirmed"] for x in samples)
    def ratio(a, b):
        return a/b if b else None
    reliability = [dict(bin=k, n=len(v), mean=float(np.mean(v, axis=0)[0]),
                        actual=float(np.mean(v, axis=0)[1])) for k, v in sorted(bins.items())]
    ece = sum(abs(v["mean"]-v["actual"])*v["n"] for v in reliability)/n if bins else None
    durations = Counter()
    for x in samples:
        durations[x["state"]] += x["duration"]
    details = []
    for segment in intervals:
        if not segment[0]["truth"]:
            continue
        valid = [x for x in segment if x["correct"] and x["confirmed"]]
        first = segment[0]["time"]
        runs = [sum(x["duration"] for x in g) for yes, g in groupby(segment, lambda a:a["correct"]) if yes]
        ids = [x["owner"] for x in segment if x["owner"]]
        recovery = []
        for j in range(1,len(segment)):
            if segment[j-1]["partial"] and not segment[j]["partial"]:
                recovery.append(next((x["time"]-segment[j]["time"] for x in segment[j:] if x["correct"]), None))
        # Forward delay only for a directly adjacent labelled release.
        end = segment[-1]["fid"]
        following = [x for x in samples if x["fid"] > end]
        release = None
        if following and following[0]["fid"] == end+1 and not following[0]["truth"]:
            for j, x in enumerate(following):
                if x["fid"] != end+1+j or x["truth"]:
                    break
                if not x["owner"]:
                    release = x["time"]-following[0]["time"]
                    break
        retained = [x for x in segment if x["correct"]]
        premature_loss = segment[-1]["time"]-retained[-1]["time"] if retained else None
        details.append(dict(early_loss_s=premature_loss,first=segment[0]["fid"], last=end,
                            acquisition_s=valid[0]["time"]-first if valid else None,
                            release_s=release, recovery_s=recovery, longest_s=max(runs, default=0.),
                            fragments=max(0,len(runs)-1), switches=sum(a!=b for a,b in zip(ids,ids[1:]))))
    partial = [x for x in samples if x["truth"] and x["partial"]]
    return dict(n=n, positives=pos, tp=tp, fp=fp, fn=pos-tp, tn=n-pos-fp,
                precision=ratio(tp,tp+fp), recall=ratio(tp,pos), f1=ratio(2*tp,pos+tp+fp),
                exact=exact, exact_recall=ratio(exact,pos), wrong=tp+fp-exact,
                exact_with_grace=sum(x["correct"] for x in samples),
                wrong_with_grace=sum(bool(x["owner"]) and not x["correct"] for x in samples),
                jersey_exact=sum(x["jersey"] for x in samples),
                partial_retention=ratio(sum(x["correct"] for x in partial),len(partial)),
                confirmed_s=durations["PLAYER_CONTROL"], grace_s=durations["CONTROL_GRACE"],
                missing_s=durations["MISSING"],
                uncertain_s=sum(durations[k] for k in ("PENDING","CONTESTED","TRACK_GAP","UNKNOWN")),
                switches=sum(x["switches"] for x in details), fragments=sum(x["fragments"] for x in details),
                longest_s=max((x["longest_s"] for x in details),default=0.),
                acquisition_s=details[0]["acquisition_s"] if len(details)==1 else None,
                release_s=details[0]["release_s"] if len(details)==1 else None,
                ece=ece, reliability=reliability, intervals=details, confusion=dict(confusion))


def simulation(case):
    from adapters.base_tracker import Observation
    from scripts.timeline_run import controls
    sequence, frames, labels = [], [], {}
    rng = np.random.default_rng(91)
    for i in range(90):
        t = i/30
        x = 100+i
        disturbed = 25 <= i < 35
        gap = case == "gap" and disturbed
        owner = "other" if case=="switch" and disturbed else "one"
        y = 136
        if case == "dribble" and disturbed:
            y += 50*np.sin((i-25)*np.pi/10)
        u = x if i < 65 else x+100
        if case=="spike" and i==76:
            u=x
        if case == "noise":
            u += rng.normal(0,18)
        players = [(owner, x), ("two", x+3 if case=="crowd" and disturbed else x+150)]
        group = [Observation("synthetic",i,t,"player",(a-18,100,a+18,200),"synthetic",1.,pid)
                 for pid, a in players]
        ball = (Observation("synthetic",i,t,"basketball",None,"missing") if gap else
                Observation("synthetic",i,t,"basketball",(u-3,y-3,u+3,y+3),"synthetic",1.))
        sequence.append((group, ball))
        frames.append(dict(frame_id=i, timestamp_s=t, u=None if gap else u, v=None if gap else y,
                           raw_u=u,raw_v=y,cov_uu=9.,cov_vv=9.,accepted=not gap,
                           people=[dict(id=p.temp_track_id, temp=p.temp_track_id, team="A",
                                        official=False, box=p.bbox_xyxy) for p in group]))
        labels[i] = dict(state="CONTROL" if i < 65 else "FREE", subject="one" if i < 65 else "",
                         expected="one",visibility="obscured" if gap else "visible")
    for f, baseline in zip(frames, controls(sequence, frames, {}), strict=True):
        f["base"] = baseline
    return features(frames), labels


def compare(frames, labels, split, costs):
    rows = []
    cases = [("baseline","chest",{}), *(("time",k,{}) for k in c.FEATURES),
             *((k,"chest",{}) for k in c.POLICIES if k!="time"),
             *(("time","chest",dict(lock=v)) for v in (0., .05, .066, .1)),
             *(("time","chest",dict(grace=v)) for v in (0., .08, .35)),
             ("patch","hand",{}), ("asymmetric","proximity",{})]

    def run(period, seq, truth, policy, feature, options):
        trials = []
        for _ in range(3):
            start = perf_counter()
            output = infer(seq, feature, policy, **options)
            trials.append(perf_counter()-start)
        values = score(seq, output, truth)
        seconds = float(np.median(trials))
        extra = (costs.get("segmentation_s",0) if feature in ("boundary","wrist") else 0)
        if policy=="baseline" and not period.startswith("synthetic"):
            seconds = costs["baseline_s"]*len(seq)/len(frames)
        if policy=="flow":
            extra += costs.get("flow_s",0)
        if policy=="patch":
            extra += costs.get("patch_s",0)
        latency = 1000*(seconds/len(seq)+extra/len(frames))
        rows.append(dict(period=period,policy=policy,feature=feature,
                         lock=None if policy in ("baseline","decay") else options.get("lock",c.LOCK_S),
                         grace=None if policy=="baseline" else options.get("grace",c.GRACE_S),
                         **values, decision_ms=seconds*1000, decision_fps=len(seq)/seconds,
                         estimated_ms_per_frame=latency, pareto=False))
    dev, test = frames[:split], frames[split:]
    for period, seq in [("calibration",dev),("evaluation",test)]:
        for policy, feature, options in cases:
            run(period,seq,labels,policy,feature,options)
    for mode in ("ball","player","ball_player"):
        run("oracle_"+mode,oracle(test, labels, mode),labels,"time","chest",{})
    for case in ("gap","noise","switch","crowd","dribble","spike"):
        seq, truth = simulation(case)
        run("synthetic_"+case,seq,truth,"time","chest",dict(lock=0.))
        for policy in ("baseline","time","asymmetric","uncertain","dribble","hmm","viterbi"):
            run("synthetic_"+case,seq,truth,policy,"chest",{})
    real = [r for r in rows if r["period"]=="evaluation"]
    def objective(r):
        return -r["exact"],r["wrong_with_grace"],-r["exact_with_grace"],r["estimated_ms_per_frame"]
    for r in real:
        r["pareto"] = not any(objective(a)!=objective(r) and
                              all(x<=y for x,y in zip(objective(a),objective(r))) for a in real)
    return rows
