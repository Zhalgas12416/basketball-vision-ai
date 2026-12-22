"""Score event coverage and precision against an independently labeled interval."""

import argparse
import json
from pathlib import Path

from basketball_run import BOX_FIELDS, CONTEXT_FIELDS, SHOT_FIELDS, box_scores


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
        reference_labeled = sum(r.get(field) is not None for r in references)
        known = [(p, r) for p, r in pairs if r.get(field) is not None]
        reported = sum(p.get(field) not in (None, "UNKNOWN") for p, _ in known)
        correct = sum(p.get(field) == r[field] for p, r in known if p.get(field) not in (None, "UNKNOWN"))
        fields[field] = dict(reference_labeled=reference_labeled, labeled=len(known), reported=reported,
                             correct=correct, coverage=reported / reference_labeled if reference_labeled else None,
                             accuracy=correct / reported if reported else None)
    return dict(predicted=len(predicted), reference=len(references), matched=count,
                precision=precision, recall=recall,
                f1=2 * count / (len(predicted) + len(references)) if predicted or references else None,
                fields=fields,
                matched_events=[dict(prediction=p["event_id"], reference=r["event_id"]) for p, r in pairs])


def compare_box_score(events, reference):
    """Compare credited totals for explicitly labeled entities and statistics."""
    scores = box_scores(events)
    report = {}
    allowed_stats = set(BOX_FIELDS + CONTEXT_FIELDS + SHOT_FIELDS)
    for group, identity in (("teams", ("team",)), ("players", ("team", "player_id"))):
        credited = {tuple(row[key] for key in identity): row for row in scores[group]}
        seen = set()
        comparisons = []
        for row in reference.get(group, []):
            key = tuple(row[k] for k in identity)
            if not all(key) or key in seen:
                raise ValueError("Expected unique, nonempty reference box-score identities")
            seen.add(key)
            totals = {stat: value for stat, value in row.items() if stat not in identity}
            if not totals or any(stat not in allowed_stats or type(value) is not int or value < 0
                                 for stat, value in totals.items()):
                raise ValueError("Reference totals require supported fields and nonnegative integers")
            exported = credited.get(key, {})
            for stat, value in totals.items():
                observed = exported.get(stat, 0 if stat in BOX_FIELDS else None)
                error = observed - value if observed is not None else None
                comparisons.append(dict(**dict(zip(identity, key)), stat=stat, reference=value, credited=observed,
                                        signed_error=error, absolute_error=abs(error) if error is not None else None))
        report[group] = comparisons
    if not any(report.values()):
        raise ValueError("Reference box score requires at least one labeled total")
    return report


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
    shot_outcome = reference.get("shot_outcome")
    if shot_outcome is not None:
        if kinds != {"SHOT_ATTEMPT"} or shot_outcome not in ("MADE", "MISSED"):
            raise ValueError("An outcome-specific reference must cover only made or missed shots")
        if any(row.get("outcome") != shot_outcome for row in labels):
            raise ValueError("Reference shot outcome lies outside its declared coverage")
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
    covered_events = events if shot_outcome is None else [
        row for row in events if row["event_type"] == "SHOT_ATTEMPT" and row.get("outcome") == shot_outcome
    ]
    report = {}
    for kind in sorted(kinds):
        scoped = [p for p in covered_events if p["event_type"] == kind
                  and first <= p["start_frame_id"] <= p["end_frame_id"] <= last]
        truth = [r for r in labels if r["event_type"] == kind]
        report[kind] = {
            "confirmed": summarize([p for p in scoped if p["status"] == "CONFIRMED"], truth),
            "including_review": summarize([p for p in scoped if p["status"] in ("CONFIRMED", "REVIEW")], truth),
        }
    result = dict(source=reference["source"], first_frame_id=first, last_frame_id=last,
                  matching="ordered_one_to_one_native_interval_overlap", per_type=report)
    if shot_outcome is not None:
        result["shot_outcome"] = shot_outcome
    if "box_score" in reference:
        confirmed = [e for e in covered_events if e["status"] == "CONFIRMED" and e["event_type"] in kinds]
        inside = [e for e in confirmed if first <= e["start_frame_id"] <= e["end_frame_id"] <= last]
        boundary = [e["event_id"] for e in confirmed if e["start_frame_id"] <= last and e["end_frame_id"] >= first
                    and (e["start_frame_id"] < first or e["end_frame_id"] > last)]
        result["box_score"] = dict(excluded_boundary_event_ids=boundary,
                                   **compare_box_score(inside, reference["box_score"]))
    return result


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
