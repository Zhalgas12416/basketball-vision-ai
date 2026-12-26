"""Score event coverage and precision against an independently labeled interval."""

import argparse
import json
from pathlib import Path

from basketball_run import BOX_FIELDS, CONTEXT_FIELDS, SHOT_FIELDS, box_scores


STAT_EVENT_TYPES = {
    **{stat: "SHOT_ATTEMPT" for stat in (
        "shot_attempts", "made", "missed", "points", "makes_without_point_value", *SHOT_FIELDS
    )},
    "passes": "PASS",
    "passes_received": "PASS",
    "assists": "ASSIST",
    "offensive_rebounds": "REBOUND",
    "defensive_rebounds": "REBOUND",
    "turnovers": "TURNOVER",
    "steals": "TURNOVER",
    "blocks": "SHOT_ATTEMPT",
}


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


def detection_counts(predicted, reference, matched, *, exhaustive=True):
    total = predicted + reference
    return dict(predicted=predicted, reference=reference, matched=matched,
                precision=matched / predicted if exhaustive and predicted else None,
                recall=matched / reference if reference else None,
                f1=2 * matched / total if exhaustive and total else None)


def summarize(predicted, references, *, exhaustive=True, include_boundaries=False):
    pairs = align(predicted, references)
    fields = {}
    errors = []
    for field in ("player_id", "recipient_id", "team", "outcome", "points"):
        reference_labeled = sum(r.get(field) not in (None, "UNKNOWN") for r in references)
        known = [(p, r) for p, r in pairs if r.get(field) not in (None, "UNKNOWN")]
        reported = correct = 0
        for prediction, label in known:
            value = prediction.get(field)
            missing = value in (None, "UNKNOWN")
            if not missing:
                reported += 1
                if value == label[field]:
                    correct += 1
                    continue
            errors.append(dict(prediction=prediction["event_id"], reference=label["event_id"],
                               field=field, reason="missing" if missing else "incorrect",
                               expected=label[field], observed=value,
                               start_frame_id=label["start_frame_id"], end_frame_id=label["end_frame_id"]))
        fields[field] = dict(reference_labeled=reference_labeled, labeled=len(known), reported=reported,
                             correct=correct, coverage=reported / reference_labeled if reference_labeled else None,
                             accuracy=correct / reported if reported else None)
    report = detection_counts(len(predicted), len(references), len(pairs), exhaustive=exhaustive)
    report["fields"] = fields
    report["field_errors"] = errors
    report["matched_events"] = [dict(prediction=p["event_id"], reference=r["event_id"]) for p, r in pairs]
    if exhaustive:
        hits = {p["event_id"] for p, _ in pairs}
        found = {r["event_id"] for _, r in pairs}
        report["false_positive_ids"] = [p["event_id"] for p in predicted if p["event_id"] not in hits]
        report["false_negative_ids"] = [r["event_id"] for r in references if r["event_id"] not in found]
    if include_boundaries:
        for match, (prediction, label) in zip(report["matched_events"], pairs, strict=True):
            for side in ("start", "end"):
                frame = f"{side}_frame_id"
                match[f"{side}_error_frames"] = (prediction[frame] - label[frame]
                                                 if label.get(f"{side}_boundary_observed", True) else None)
    return report


def micro_summary(rows):
    totals = detection_counts(sum(r["predicted"] for r in rows), sum(r["reference"] for r in rows),
                              sum(r["matched"] for r in rows))
    player = {key: sum(r["fields"]["player_id"][key] for r in rows)
              for key in ("reference_labeled", "labeled", "reported", "correct")}
    labeled, reported = player["reference_labeled"], player["reported"]
    player["accuracy"] = player["correct"] / reported if reported else None
    player["coverage"] = reported / labeled if labeled else None
    totals["player_id"] = player
    return totals


def coverage_intervals(reference, kinds, first, last):
    """Validate closed, non-overlapping intervals that were exhaustively annotated."""
    coverage = reference["coverage_intervals"]
    if not isinstance(coverage, dict) or set(coverage) != kinds:
        raise ValueError("Specify exhaustive coverage intervals for every declared event type")
    normalized = {}
    for kind, intervals in coverage.items():
        if not isinstance(intervals, list):
            raise ValueError("Coverage intervals must be lists of native bounds")
        merged = []
        previous = first - 1
        for interval in intervals:
            if (not isinstance(interval, list) or len(interval) != 2 or any(type(i) is not int for i in interval)
                    or not previous < interval[0] <= interval[1] <= last):
                raise ValueError("Coverage intervals must be ordered, disjoint and inside the source interval")
            if merged and interval[0] == previous+1:
                merged[-1][1] = interval[1]
            else:
                merged.append(list(interval))
            previous = interval[1]
        normalized[kind] = merged
    return normalized


def coverage_relation(event, intervals):
    start, end = event["start_frame_id"], event["end_frame_id"]
    for first, last in intervals:
        if first <= start <= end <= last:
            return "inside"
        if start <= last and first <= end:
            return "boundary"
    return "outside"


def scoped_summary(scoped, truth, intervals):
    def relation(event):
        return coverage_relation(event, intervals)

    if any(relation(event) == "boundary" for event in truth):
        raise ValueError("Reference events cannot straddle an exhaustive coverage boundary")
    report = {}
    for status, statuses in (("confirmed", {"CONFIRMED"}), ("including_review", {"CONFIRMED", "REVIEW"})):
        candidates = [p for p in scoped if p["status"] in statuses]
        report[status] = summarize([p for p in candidates if relation(p) == "inside"],
                                   [r for r in truth if relation(r) == "inside"], include_boundaries=True)
        report.setdefault("selected_outside_exhaustive", {})[status] = summarize(
            [p for p in candidates if relation(p) == "outside"], [r for r in truth if relation(r) == "outside"],
            exhaustive=False, include_boundaries=True)
    report["boundary_prediction_ids"] = [p["event_id"] for p in scoped
                                         if p["status"] in ("CONFIRMED", "REVIEW") and relation(p) == "boundary"]
    report["exhaustive_frames"] = sum(last-first+1 for first, last in intervals)
    return report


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


def compare_scoped_box_score(events, reference, coverage):
    stats = {stat for group in ("teams", "players") for row in reference.get(group, [])
             for stat in row if stat not in ("team", "player_id")}
    if any(stat not in STAT_EVENT_TYPES or not coverage.get(STAT_EVENT_TYPES[stat]) for stat in stats):
        raise ValueError("Each scoped statistic requires exhaustive coverage of its contributing event type")
    kinds = {STAT_EVENT_TYPES[stat] for stat in stats}
    eligible = [event for event in events if event["status"] == "CONFIRMED" and event["event_type"] in kinds]
    inside, boundary = [], []
    for event in eligible:
        relation = coverage_relation(event, coverage[event["event_type"]])
        if relation == "inside":
            inside.append(event)
        elif relation == "boundary":
            boundary.append(event["event_id"])
    return dict(included_event_ids=[event["event_id"] for event in inside],
                excluded_boundary_event_ids=boundary, **compare_box_score(inside, reference))


def evaluate(events, reference):
    first, last = reference["first_frame_id"], reference["last_frame_id"]
    if type(first) is not int or type(last) is not int or not 0 <= first <= last:
        raise ValueError("Expected a valid annotated native interval")
    if not reference.get("source") or not reference.get("event_types"):
        raise ValueError("State the reference source and labeled event types")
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
    coverage = None
    if "coverage_intervals" in reference:
        coverage = coverage_intervals(reference, kinds, first, last)
        if "box_score" in reference and any(intervals != [[first, last]] for intervals in coverage.values()):
            raise ValueError("Box-score comparison requires complete event coverage across the entire interval")
    if "scoped_box_score" in reference and (coverage is None or shot_outcome is not None):
        raise ValueError("Scoped box-score comparison requires event-type coverage without an outcome filter")
    covered_events = events if shot_outcome is None else [
        row for row in events if row["event_type"] == "SHOT_ATTEMPT" and row.get("outcome") == shot_outcome
    ]
    report = {}
    for kind in sorted(kinds):
        candidates = [p for p in covered_events if p["event_type"] == kind]
        scoped = [p for p in candidates if first <= p["start_frame_id"] <= p["end_frame_id"] <= last]
        truth = [r for r in labels if r["event_type"] == kind]
        if coverage is not None:
            scoped.extend(p for p in candidates if (p["start_frame_id"] < first or p["end_frame_id"] > last)
                          and any(p["start_frame_id"] <= b and a <= p["end_frame_id"] for a,b in coverage[kind]))
            report[kind] = scoped_summary(scoped, truth, coverage[kind])
            continue
        report[kind] = {
            "confirmed": summarize([p for p in scoped if p["status"] == "CONFIRMED"], truth),
            "including_review": summarize([p for p in scoped if p["status"] in ("CONFIRMED", "REVIEW")], truth),
        }
    result = dict(source=reference["source"], first_frame_id=first, last_frame_id=last,
                  matching="ordered_one_to_one_native_interval_overlap", per_type=report)
    result["micro"] = {mode: micro_summary([row[mode] for row in report.values()])
                       for mode in ("confirmed", "including_review")}
    if shot_outcome is not None:
        result["shot_outcome"] = shot_outcome
    if coverage is not None:
        result["coverage_intervals"] = coverage
    if "box_score" in reference:
        confirmed = [e for e in covered_events if e["status"] == "CONFIRMED" and e["event_type"] in kinds]
        inside = [e for e in confirmed if first <= e["start_frame_id"] <= e["end_frame_id"] <= last]
        boundary = [e["event_id"] for e in confirmed if e["start_frame_id"] <= last and e["end_frame_id"] >= first
                    and (e["start_frame_id"] < first or e["end_frame_id"] > last)]
        result["box_score"] = dict(excluded_boundary_event_ids=boundary,
                                   **compare_box_score(inside, reference["box_score"]))
    if "scoped_box_score" in reference:
        result["scoped_box_score"] = compare_scoped_box_score(events, reference["scoped_box_score"], coverage)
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
