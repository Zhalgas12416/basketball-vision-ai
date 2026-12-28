"""Cached shot candidate fusion, strictly review-only, no media or models."""
from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path

from evaluation.event_replay import scoped_summary
from scripts.basketball_run import box_scores


def shots(rows, first, last):
    found=set()
    result=[]
    for e in rows:
        if e["event_type"]!="SHOT_ATTEMPT":
            continue
        i=e["event_id"]
        if not isinstance(i,str) or not i or i in found:
            raise ValueError("duplicate or invalid event id")
        found.add(i)
        a,b=e["start_frame_id"],e["end_frame_id"]
        if type(a) is not int or type(b) is not int or not first<=a<=b<=last:
            raise ValueError("Shot evidence bounds outside pinned interval")
        if e["status"]!="REVIEW":
            raise ValueError("Expected review-only shot input; do not downgrade confirmed events")
        result.append(e)
    return result


def overlaps(a,b):
    return max(a["start_frame_id"],b["start_frame_id"])<=min(a["end_frame_id"],b["end_frame_id"])


def provisional(e,source):
    return dict(event_type="SHOT_ATTEMPT",status="REVIEW",outcome="UNKNOWN",
                team=None,player_id=None,recipient_id=None,points=None,
                event_id=f"{source}:{e['event_id']}",
                start_frame_id=e["start_frame_id"],end_frame_id=e["end_frame_id"],
                sources=[f"{source}:{e['event_id']}"],
                ambiguous_cross_source=False,evidence=[])


def fuse(adaptive,pilot,first,last):
    """Preserve primary evidence bounds, append only disjoint pilot proposals.

    An overlap means corroboration, not identity; ambiguous overlaps are flagged
    and no times are merged. Within-stream duplicate semantics are untouched.
    """
    a=shots(adaptive,first,last)
    p=shots(pilot,first,last)
    output=[provisional(e,"adaptive") for e in a]
    for e in p:
        hits=[i for i,f in enumerate(a) if overlaps(e,f)]
        if not hits:
            output.append(provisional(e,"pilot"))
        else:
            for i in hits:
                output[i]["sources"].append(f"pilot:{e['event_id']}")
                output[i]["ambiguous_cross_source"] |= len(hits)>1
    return sorted(output,key=lambda e:(e["start_frame_id"],e["end_frame_id"],e["event_id"]))


def compare(adaptive,pilot,union,reference):
    first,last=reference["first_frame_id"],reference["last_frame_id"]
    truth=[e for e in reference["events"] if e["event_type"]=="SHOT_ATTEMPT"]
    cov=reference["coverage_intervals"]["SHOT_ATTEMPT"]
    result={}
    for method,rows in (("adaptive",shots(adaptive,first,last)),
                        ("pilot",shots(pilot,first,last)),
                        ("union",shots(union,first,last))):
        s=scoped_summary(rows,truth,cov)
        i=s["including_review"]
        o=s["selected_outside_exhaustive"]["including_review"]
        result[method]=dict(
            proposals=len(rows),inside_matches=i["matched"],inside_proposals=i["predicted"],
            inside_reference=i["reference"],inside_precision=i["precision"],inside_recall=i["recall"],
            outside_proposals=o["predicted"],outside_matches=o["matched"],
            boundary_proposals=len(s["boundary_prediction_ids"]),
            confirmed=sum(e["status"]=="CONFIRMED" for e in rows),
        )
    if any(e.get(k) is not None for e in union for k in ("player_id","recipient_id","team","points")):
        raise ValueError("Provisional review must not claim named actors or credit")
    if any(e.get("outcome")!="UNKNOWN" for e in union):
        raise ValueError("Provisional review must not claim an outcome")
    scores=box_scores(union)
    if scores["teams"] or scores["players"]:
        raise ValueError("Review union unexpectedly generated credit")
    return result


def validate_summary(summary,source,camera,first,last,count):
    if (summary.get("source_sha256"),summary.get("camera_sha256"),summary.get("first"),
        summary.get("last"),summary.get("frames"),summary.get("attempts")) != (
            source,camera,first,last,last-first+1,count):
        raise ValueError("Pilot summary differs from pinned source/camera/native interval/count")


def pinned(path,expected):
    with path.open("rb") as stream:
        if file_digest(stream,"sha256").hexdigest()!=expected:
            raise ValueError("Input SHA-256 pin mismatch")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("adaptive","pilot","summary","reference"):
        cli.add_argument("--"+name,type=Path,required=True)
        cli.add_argument("--"+name+"-sha256",required=True)
    cli.add_argument("--masked-source-sha256",required=True)
    cli.add_argument("--camera-sha256",required=True)
    cli.add_argument("--first",type=int,required=True)
    cli.add_argument("--last",type=int,required=True)
    cli.add_argument("--same-native-clock-reviewed",action="store_true")
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    if not args.same_native_clock_reviewed:
        raise ValueError("Require prior verified same-recording native timeline lineage")
    a=pinned(args.adaptive,args.adaptive_sha256)
    p=pinned(args.pilot,args.pilot_sha256)
    s=pinned(args.summary,args.summary_sha256)
    validate_summary(s,args.masked_source_sha256,args.camera_sha256,args.first,args.last,len(p))
    union=fuse(a,p,args.first,args.last)  # Reference not opened until all proposals fixed.
    truth=pinned(args.reference,args.reference_sha256)
    if (truth["first_frame_id"],truth["last_frame_id"])!=(args.first,args.last):
        raise ValueError("Reference native interval mismatch")
    metrics=compare(a,p,union,truth)
    report={"scope":"Previously exposed development cache; review candidates, not scoring accuracy",
            "metrics":metrics,"ambiguous_overlaps":sum(r["ambiguous_cross_source"] for r in union)}
    with args.out.open("x",encoding="utf-8") as stream:
        json.dump({"report":report,"review_queue":union},stream,indent=2,sort_keys=True)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
