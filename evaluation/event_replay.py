"""Score event coverage and precision against an independently labeled interval."""

import argparse
import json
from pathlib import Path


def align(predicted, references):
    """Maximum ordered one-to-one overlap, preferring smaller endpoint error."""
    predicted = sorted(predicted, key=lambda e: (e["start_frame_id"], e["end_frame_id"]))
    references = sorted(references, key=lambda e: (e["start_frame_id"], e["end_frame_id"]))
    table = [[(0, 0, None) for _ in range(len(references) + 1)] for _ in range(len(predicted) + 1)]
    for i, p in enumerate(predicted, 1):
        for j, r in enumerate(references, 1):
            options = [(*table[i-1][j][:2], "up"), (*table[i][j-1][:2], "left")]
            a, b = p["start_frame_id"], p["end_frame_id"]
            x, y = r["start_frame_id"], r["end_frame_id"]
            if max(a, x) <= min(b, y):
                count, score, _ = table[i-1][j-1]
                options.append((count + 1, score - abs(a-x) - abs(b-y), "pair"))
            table[i][j] = max(options, key=lambda option: option[:2])
    pairs = []
    i, j = len(predicted), len(references)
    while i and j:
        action = table[i][j][2]
        if action == "pair":
            pairs.append((predicted[i-1], references[j-1]))
        i -= action in ("up", "pair")
        j -= action in ("left", "pair")
    return pairs[::-1]


def summarize(predicted, references):
    pairs = align(predicted, references)
    count = len(pairs)
    precision = count / len(predicted) if predicted else None
    recall = count / len(references) if references else None
    fields = {}
    for field in ("player_id", "recipient_id", "team", "outcome", "points"):
        known = [(p, r) for p, r in pairs if r.get(field) is not None]
        fields[field] = dict(labeled=len(known), reported=sum(p.get(field) not in (None, "UNKNOWN") for p, _ in known),
                             correct=sum(p.get(field) == r[field] for p, r in known))
    return dict(predicted=len(predicted), reference=len(references), matched=count,
                precision=precision, recall=recall,
                f1=2 * count / (len(predicted) + len(references)) if predicted or references else None,
                fields=fields,
                matched_events=[dict(prediction=p["event_id"], reference=r["event_id"]) for p, r in pairs])


def evaluate(events, reference):
    first, last = reference["first_frame_id"], reference["last_frame_id"]
    if type(first) is not int or type(last) is not int or not 0 <= first <= last:
        raise ValueError("Expected a valid annotated native interval")
    if not reference.get("source") or not reference.get("event_types"):
        raise ValueError("State the reference source and exhaustively labeled event types")
    kinds = set(reference["event_types"])
    labels = reference["events"]
    if any(r["event_type"] not in kinds for r in labels):
        raise ValueError("Reference event type lies outside its declared coverage")
    for rows in (events, labels):
        ids = set()
        for row in rows:
            start, end = row["start_frame_id"], row["end_frame_id"]
            if not row["event_id"] or row["event_id"] in ids:
                raise ValueError("Event IDs must be unique within each input")
            ids.add(row["event_id"])
            if type(start) is not int or type(end) is not int or not 0 <= start <= end:
                raise ValueError("Expected ordered native event bounds")
    if any(not first <= r["start_frame_id"] <= r["end_frame_id"] <= last for r in labels):
        raise ValueError("Reference events must lie inside the annotated interval")
    report = {}
    for kind in sorted(kinds):
        scoped = [p for p in events if p["event_type"] == kind
                  and first <= p["start_frame_id"] <= p["end_frame_id"] <= last]
        truth = [r for r in labels if r["event_type"] == kind]
        report[kind] = {
            "confirmed": summarize([p for p in scoped if p["status"] == "CONFIRMED"], truth),
            "including_review": summarize([p for p in scoped if p["status"] in ("CONFIRMED", "REVIEW")], truth),
        }
    return dict(source=reference["source"], first_frame_id=first, last_frame_id=last,
                matching="ordered_one_to_one_native_interval_overlap", per_type=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("events", "reference", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = evaluate(json.loads(args.events.read_text(encoding="utf-8-sig")),
                      json.loads(args.reference.read_text(encoding="utf-8-sig")))
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
