"""Blinded, metadata-only jersey diagnostic; never reads pixels or runs models."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256, file_digest
import json
from pathlib import Path
import re

from adapters.base_tracker import Observation
from identification.track_stitcher import split_track

SEED = 5729
PER_STRATUM = 15
MIN_SPACING = .2
HEIGHTS = ("<160", "160-199", "200+")
STRATA = tuple(f"{t}:{h}" for t in ("A", "B") for h in HEIGHTS)
COLUMNS = "clip_id frame_id timestamp_s temp_track_id box active calibration prior_team".split()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def panel_digest(panel):
    return sha256(canonical(panel)).hexdigest()


def rank(seed, key):
    return sha256(canonical([seed, key])).hexdigest()


def height(row):
    return row["box"][3] - row["box"][1]


def height_bin(h):
    return HEIGHTS[0] if h < 160 else HEIGHTS[1] if h < 200 else HEIGHTS[2]


def select_panel(rows, *, seed=SEED, per_stratum=PER_STRATUM):
    """Select once from frozen boxes; never branch on OCR output or review labels."""
    if type(seed) is not int or type(per_stratum) is not int or per_stratum < 1:
        raise ValueError("Invalid sampling configuration")
    groups, lookup, clips = defaultdict(list), {}, set()
    for row in rows:
        clip, tid, fid = row["clip_id"], row["temp_track_id"], row["frame_id"]
        key = clip, tid, fid
        if key in lookup:
            raise ValueError("duplicate track/frame row")
        lookup[key] = row
        clips.add(clip)
        groups[clip, tid].append(Observation(
            clip, fid, row["timestamp_s"], "player", tuple(row["box"]),
            "manual", temp_track_id=tid,
        ))
    if len(clips) != 1:
        raise ValueError("Expected a single development clip")
    pools = defaultdict(list)
    rejected_mixed = 0
    eligible_segments = 0
    for (clip, tid), obs in sorted(groups.items()):
        obs.sort(key=lambda x: x.frame_id)
        alternatives = []
        for segment in split_track(obs):
            allrows = [lookup[clip, tid, x.frame_id] for x in segment]
            eligible = [r for r in allrows if r["active"] is True
                        and r["calibration"] is False and r["prior_team"] in ("A", "B")]
            teams = {r["prior_team"] for r in eligible}
            if len(teams) > 1:
                rejected_mixed += 1
                continue
            if not teams:
                continue
            eligible_segments += 1
            chosen = []
            # Size is an observable proxy, NOT a claim of readability.
            for r in sorted(eligible, key=lambda x: (-height(x), x["frame_id"])):
                if all(abs(r["timestamp_s"]-q["timestamp_s"]) >= MIN_SPACING-1e-9
                       for q in chosen):
                    chosen.append(r)
                    if len(chosen) == 3:
                        break
            key = [clip, tid, segment[0].frame_id, segment[-1].frame_id]
            label = f"{next(iter(teams))}:{height_bin(max(map(height, chosen)))}"
            caseid = rank(seed, key)[:24]
            crops = [
                dict(crop_id=f"{caseid}:{j}", frame_id=r["frame_id"],
                     timestamp_s=r["timestamp_s"], box=list(r["box"]))
                for j,r in enumerate(sorted(chosen, key=lambda x: x["frame_id"]))
            ]
            alternatives.append((rank(seed, key), dict(
                case_id=caseid, clip=clip, track=tid, stratum=label,
                first=segment[0].frame_id, last=segment[-1].frame_id, crops=crops,
            )))
        if alternatives:
            # One per temporary track, selected without reading labels or predictions.
            _, case = min(alternatives, key=lambda item: item[0])
            pools[case["stratum"]].append(case)
    cases = []
    selected = {}
    for label in STRATA:
        pool = sorted(pools[label], key=lambda x: x["case_id"])
        subset = pool[:per_stratum]
        selected[label] = len(subset)
        cases.extend(subset)
    return dict(schema="identity-panel-v1", seed=seed, per_stratum=per_stratum,
                eligible_segments=eligible_segments, mixed_team_segments=rejected_mixed,
                available_by_stratum={k:len(pools[k]) for k in STRATA},
                selected_by_stratum=selected, cases=cases)


def validate_number(value):
    # Keep 0 and 00 distinct; leading zero in any other number is invalid.
    if value is not None and (not isinstance(value,str)
                             or re.fullmatch(r"00|0|[1-9][0-9]?",value) is None):
        raise ValueError("Invalid jersey number; use a canonical string or null")
    return value


def review_candidate(values):
    nonempty = [v for v in values if v is not None]
    return nonempty[0] if len(nonempty) >= 2 and len(set(nonempty)) == 1 else None


def score_panel(panel, reference, baseline, candidate):
    """Compare paired fixed predictions; all outputs are provisional reviews."""
    pin = panel_digest(panel)
    for data in (reference, baseline, candidate):
        if data.get("panel_sha256") != pin:
            raise ValueError("Panel pin mismatch")
    if reference.get("draft") is True:
        raise ValueError("Reference is still a draft")
    if not isinstance(reference.get("reviewer"), str) or not reference["reviewer"].strip():
        raise ValueError("Missing independent reviewer")
    cases = panel["cases"]
    expected = {c["case_id"] for c in cases}
    crop_ids = [x["crop_id"] for c in cases for x in c["crops"]]
    if len(expected) != len(cases) or len(set(crop_ids)) != len(crop_ids):
        raise ValueError("Duplicate case or crop ID")
    if set(reference["cases"]) != expected:
        raise ValueError("Reference case coverage mismatch")
    predictions = {"baseline":baseline["predictions"], "candidate":candidate["predictions"]}
    for pred in predictions.values():
        if set(pred) != set(crop_ids):
            raise ValueError("Prediction crop coverage mismatch")
        for value in pred.values():
            validate_number(value)
    counts = {name:Counter() for name in predictions}
    metrics = Counter()
    paired = Counter()
    for c in cases:
        ids = [x["crop_id"] for x in c["crops"]]
        label = reference["cases"][c["case_id"]]
        if label["status"] == "invalid_track":
            if not isinstance(label.get("reason"), str) or not label["reason"].strip():
                raise ValueError("Missing invalid-track reason")
            metrics["excluded_invalid_track"] += 1
            continue
        if label["status"] != "ok" or set(label["crops"]) != set(ids):
            raise ValueError("Reference crop coverage mismatch")
        truth = []
        for i in ids:
            lab = label["crops"][i]
            state, number = lab["state"], validate_number(lab["number"])
            if state not in ("readable","partial","unreadable") or ((state=="readable") != (number is not None)):
                raise ValueError("Reference readability mismatch")
            if number is not None:
                truth.append(number)
        if len(set(truth)) > 1:
            raise ValueError("Conflicting reference numbers; mark invalid track")
        expected_number = truth[0] if truth else None
        metrics["readable_segments" if truth else "nonreadable_segments"] += 1
        metrics["segments_with_two_readable_crops"] += len(truth) >= 2
        metrics["segments_with_two_selected_crops"] += len(ids) >= 2
        metrics["readable_crops"] += len(truth)
        metrics["nonreadable_crops"] += len(ids)-len(truth)
        results = {}
        for method,pred in predictions.items():
            m = counts[method]
            for i in ids:
                v = pred[i]
                actual = label["crops"][i]["number"]
                if v is not None:
                    m["returned_crops"] += 1
                    if actual is None:
                        m["unsupported_crop_outputs"] += 1
                    elif v == actual:
                        m["correct_readable_crops"] += 1
                    else:
                        m["wrong_readable_crops"] += 1
            estimate = review_candidate([pred[i] for i in ids])
            result = ("abstain" if estimate is None else
                      "unsupported_review" if expected_number is None else
                      "correct_review" if estimate == expected_number else "wrong_review")
            m[result] += 1
            results[method] = result
        b, n = results["baseline"], results["candidate"]
        paired["gained_correct"] += n=="correct_review" and b!="correct_review"
        paired["lost_correct"] += b=="correct_review" and n!="correct_review"
        paired["new_wrong_review"] += n=="wrong_review" and b!="wrong_review"
        paired["new_unsupported_review"] += n=="unsupported_review" and b!="unsupported_review"
    base, new = counts["baseline"], counts["candidate"]
    fields = ("correct_review","wrong_review","unsupported_review","abstain",
              "returned_crops","unsupported_crop_outputs","correct_readable_crops","wrong_readable_crops")
    def precision(m):
        total = m["correct_review"]+m["wrong_review"]+m["unsupported_review"]
        return m["correct_review"]/total if total else None
    bp,np = precision(base),precision(new)
    minimum = (metrics["readable_segments"] >= 30 and metrics["nonreadable_segments"] >= 30
               and metrics["segments_with_two_readable_crops"] >= 15)
    gate = bool(minimum and paired["gained_correct"]-paired["lost_correct"] >= 6
                and not paired["new_wrong_review"] and not paired["new_unsupported_review"]
                and (bp is None or (np is not None and np >= bp)))
    return {**{k:metrics[k] for k in ("readable_segments","nonreadable_segments",
                                    "readable_crops","nonreadable_crops","excluded_invalid_track",
                                    "segments_with_two_readable_crops","segments_with_two_selected_crops")},
            "baseline":{**{k:base[k] for k in fields},"review_precision":bp},
            "candidate":{**{k:new[k] for k in fields},"review_precision":np},
            "paired":{k:paired[k] for k in ("gained_correct","lost_correct","new_wrong_review","new_unsupported_review")},
            "adequate_label_cohort":minimum, "diagnostic_gate":gate,
            "scope":"exposed single-game descriptive pilot; never production confirmation"}


def checked_table(path, pin):
    import pyarrow.parquet as pq
    with path.open("rb") as stream:
        if file_digest(stream,"sha256").hexdigest()!=pin:
            raise ValueError("Frozen cache digest mismatch")
    # Read only the projection that excludes any recognition output.
    return pq.read_table(path, columns=COLUMNS).to_pylist()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cmds=cli.add_subparsers(dest="command",required=True)
    select=cmds.add_parser("select")
    select.add_argument("--table",type=Path,required=True)
    select.add_argument("--sha256",required=True)
    select.add_argument("--out",type=Path,required=True)
    score=cmds.add_parser("score")
    for name in ("panel","reference","baseline","candidate"):
        score.add_argument("--"+name,type=Path,required=True)
    score.add_argument("--panel-sha256",required=True)
    args=cli.parse_args()
    if args.command=="select":
        panel=select_panel(checked_table(args.table,args.sha256))
        panel["input_sha256"]=args.sha256
        # Exclusive creation prevents accidental resampling/overwriting.
        with args.out.open("x",encoding="utf-8") as f:
            json.dump(panel,f,indent=2,sort_keys=True,allow_nan=False)
        print(json.dumps({k:v for k,v in panel.items() if k!="cases"} |
                         {"panel_sha256":panel_digest(panel),"cases":len(panel["cases"]),
                          "crops":sum(len(c["crops"]) for c in panel["cases"])},indent=2))
    else:
        panel=load_json(args.panel)
        if panel_digest(panel) != args.panel_sha256:
            raise ValueError("Panel differs from predeclared pin")
        print(json.dumps(score_panel(panel, *(load_json(getattr(args,k)) for k in
              ("reference","baseline","candidate"))),indent=2))


if __name__=="__main__":
    main()
