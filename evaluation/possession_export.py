"""Evaluate exported possession, keeping coverage separate from owner accuracy."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import pyarrow.parquet as pq

from scripts.possession_evaluation import match


def evaluate(predictions, players, labels, first_frame, ball_rows=None):
    people = defaultdict(list)
    for player in players:
        key = player["clip_id"], player["frame_id"]
        people[key].append(dict(id=player["temp_track_id"], team=player["team"],
                                official=bool(player.get("reference_role_veto") or player.get("possession_role_veto")),
                                box=[player[k] for k in ("x1", "y1", "x2", "y2")]))
    indexed = {(r["clip_id"], int(r["frame_id"])): r for r in predictions}
    if len(indexed) != len(predictions):
        raise ValueError("Possession predictions must have unique clip and frame keys")
    balls = None
    if ball_rows is not None:
        balls = {(r["clip_id"], r["frame_id"]): r for r in ball_rows}
        if len(balls) != len(ball_rows) or balls.keys() != indexed.keys():
            raise ValueError("Ball trajectory and possession require identical unique frame keys")
        if any(abs(float(indexed[k]["timestamp_s"]) - balls[k]["timestamp_s"]) > 1e-6 for k in balls):
            raise ValueError("Ball trajectory and possession timestamps differ")
    counts, states, gaps, details = Counter(), Counter(), Counter(), []
    seen = set()
    for label in labels:
        key = label["clip_id"], int(label["frame_id"])
        if key[1] < first_frame or label["state"] == "UNKNOWN":
            continue
        if key in seen:
            raise ValueError("Duplicate possession reference frame")
        seen.add(key)
        prediction = indexed.get(key, {})
        status = prediction.get("possession_status", "OUTSIDE_PREDICTION")
        states[status] += 1
        control = status in ("CONFIRMED_IDENTITY", "TEMPORARY_IDENTITY")
        truth = label["state"] == "CONTROL"
        counts["reference_frames"] += 1
        counts["reference_controls"] += truth
        counts["control_calls"] += control
        counts["true_control_calls"] += control and truth
        counts["false_control_calls"] += control and not truth
        counts["named_control_calls"] += status == "CONFIRMED_IDENTITY"
        counts["named_true_control_calls"] += truth and status == "CONFIRMED_IDENTITY"
        counts["abstentions"] += status in ("UNKNOWN", "CONTESTED", "OUTSIDE_PREDICTION")
        expected = None
        if truth and all(label.get(k) for k in ("cx", "cy", "height", "team")):
            expected = match({"people": people[key]}, label)
        counts["localizable_reference_controls"] += expected is not None
        if control and expected is not None:
            counts["localizable_control_calls"] += 1
            counts["correct_localizable_owner_calls"] += prediction["temporary_track_id"] == expected
        gap = None
        if truth and not control:
            if not prediction:
                gap = "outside_prediction"
            elif prediction.get("ball_u") in (None, "") or prediction.get("ball_v") in (None, ""):
                gap = "no_accepted_ball_observation"
                if balls is not None:
                    ball = balls[key]
                    gap = ("ball_observation_rejected" if ball["raw_u"] is not None and ball["raw_v"] is not None
                           else "no_raw_ball_detection")
            elif expected is None:
                gap = "no_unique_reference_owner_match"
            else:
                gap = "observed_inputs_without_control"
        elif control and not truth:
            gap = "control_on_official_reference" if label["state"] == "OFFICIAL" else "control_on_noncontrol_reference"
        elif control and expected is not None and prediction["temporary_track_id"] != expected:
            gap = "different_owner_from_reference_match"
        if gap:
            gaps[gap] += 1
        details.append(dict(clip_id=key[0], frame_id=key[1], reference=label["state"], evidence_gap=gap,
                            status=status, expected_track=expected, track=prediction.get("temporary_track_id"),
                            named_owner=prediction.get("controller")))

    def ratio(a, b):
        return counts[a] / counts[b] if counts[b] else None

    return dict(counts=counts, statuses=states, evidence_gaps=gaps,
                control_precision=ratio("true_control_calls", "control_calls"),
                control_recall=ratio("true_control_calls", "reference_controls"),
                named_control_coverage=ratio("named_true_control_calls", "reference_controls"),
                owner_accuracy_on_localizable_calls=ratio("correct_localizable_owner_calls", "localizable_control_calls"),
                owner_recall_on_localizable_references=ratio("correct_localizable_owner_calls", "localizable_reference_controls"),
                rows=details)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "players", "labels", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--ball-trajectory", type=Path, help="separate missing detections from filtered observations")
    parser.add_argument("--first-frame", type=int, default=0)
    args = parser.parse_args()
    report = evaluate(read_csv(args.predictions), pq.read_table(args.players).to_pylist(),
                      read_csv(args.labels), args.first_frame,
                      pq.read_table(args.ball_trajectory).to_pylist() if args.ball_trajectory else None)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
