"""Corroborate visually observed shots with one-to-one scoreboard changes."""

from collections import Counter


def corroborate_shots(events, updates):
    """Credit a team only when neither side of the timing match is ambiguous."""
    shots = [(index, event) for index, event in enumerate(events)
             if event["event_type"] == "SHOT_ATTEMPT" and event["status"] != "REJECTED"]
    pairs = []
    for update in updates:
        time = update["timestamp_s"]
        hits = [index for index, event in shots if 0 <= time - event["end_timestamp_s"] <= 4.]
        pairs.append((update, hits))
    counts = Counter(index for _, hits in pairs for index in hits)
    for update, hits in pairs:
        if len(hits) != 1 or counts[hits[0]] != 1:
            continue
        event = events[hits[0]]
        if (event["status"] != "REVIEW" or event["outcome"] == "MISSED"
                or event["team"] not in (None, update["team"])
                or not any(row["kind"] in ("near_rim", "first_observed_below_rim", "rim_crossing") for row in event["evidence"])):
            continue
        if event["player_id"] is not None:
            event["shooter_candidate_id"] = event["player_id"]
        event.update(status="CONFIRMED", outcome="MADE", team=update["team"], player_id=None,
                     points=update["points"], shot_value=update["points"], confidence=None)
        event["evidence"].append(update)
