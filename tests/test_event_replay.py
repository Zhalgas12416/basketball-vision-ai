import unittest

from evaluation.event_replay import evaluate


class EventReplayTests(unittest.TestCase):
    def test_field_errors_separate_missing_wrong_and_unknown_truth(self):
        shot = dict(event_type="SHOT_ATTEMPT", start_frame_id=8, end_frame_id=15)
        label = dict(shot, event_id="S", points=0, outcome="MISSED", player_id="UNKNOWN", team="A")
        ref = dict(source="fixture", first_frame_id=0, last_frame_id=20, events=[label],
                   event_types=["SHOT_ATTEMPT"], coverage_intervals={"SHOT_ATTEMPT": [[0, 20]]})
        proposal = dict(shot, event_id="P", status="REVIEW", points=2, outcome="MADE",
                        player_id="A#2", team="UNKNOWN")
        result = evaluate([proposal], ref)["per_type"]["SHOT_ATTEMPT"]
        self.assertEqual(result["confirmed"]["field_errors"], [])
        self.assertEqual(result["confirmed"]["false_negative_ids"], ["S"])
        errors = result["including_review"]["field_errors"]
        self.assertCountEqual([(e["field"], e["reason"]) for e in errors],
                              [("points", "incorrect"), ("outcome", "incorrect"), ("team", "missing")])
        for error in errors:
            self.assertEqual((error["prediction"], error["reference"]), ("P", "S"))
            self.assertEqual((error["start_frame_id"], error["end_frame_id"]), (8, 15))
            self.assertEqual(error["expected"], label[error["field"]])
            self.assertEqual(error["observed"], proposal[error["field"]])

    def test_micro_counts_and_exact_errors_respect_scope_and_status(self):
        def row(key, kind, start, player=None, status="CONFIRMED"):
            return dict(event_id=key, event_type=kind, start_frame_id=start, end_frame_id=start+2,
                        player_id=player, status=status)

        reference = dict(source="fixture", first_frame_id=0, last_frame_id=60,
                         event_types=["PASS", "REBOUND"],
                         coverage_intervals={"PASS": [[0, 20]], "REBOUND": [[0, 60]]},
                         events=[row("A", "PASS", 1, "A#5"), row("B", "PASS", 10, "B#2"),
                                 row("C", "REBOUND", 25), row("D", "PASS", 40, "B#1")])
        events = [row("good", "PASS", 1, "A#5"), row("duplicate", "PASS", 2),
                  row("pending", "PASS", 10, "B#3", "REVIEW"), row("boundary", "PASS", 20),
                  row("outside", "PASS", 50), row("discarded", "REBOUND", 25, status="REJECTED")]
        result = evaluate(events, reference)
        passes, rebounds = (result["per_type"][kind] for kind in ("PASS", "REBOUND"))
        self.assertEqual(passes["confirmed"]["false_negative_ids"], ["B"])
        self.assertEqual(passes["including_review"]["false_negative_ids"], [])
        self.assertEqual(passes["confirmed"]["false_positive_ids"], ["duplicate"])
        self.assertEqual(passes["boundary_prediction_ids"], ["boundary"])
        self.assertNotIn("false_positive_ids", passes["selected_outside_exhaustive"]["confirmed"])
        self.assertEqual(rebounds["including_review"]["false_negative_ids"], ["C"])
        confirmed, proposals = (result["micro"][mode] for mode in ("confirmed", "including_review"))
        self.assertEqual((confirmed["precision"], confirmed["recall"], confirmed["f1"]), (.5, 1/3, .4))
        self.assertEqual(confirmed["player_id"]["coverage"], .5)
        self.assertEqual(proposals["player_id"]["accuracy"], .5)
        self.assertEqual(proposals["f1"], 2/3)

    def test_no_predictions_leave_precision_and_attribution_undefined(self):
        reference = dict(source="fixture", first_frame_id=0, last_frame_id=10, event_types=["PASS"],
                         events=[dict(event_id="R", event_type="PASS", start_frame_id=1, end_frame_id=3,
                                      player_id="A#1")])
        result = evaluate([], reference)["micro"]["confirmed"]
        self.assertIsNone(result["precision"])
        self.assertIsNone(result["player_id"]["accuracy"])
        self.assertEqual((result["recall"], result["f1"], result["player_id"]["coverage"]), (0, 0, 0))

    def test_partial_reference_keeps_selected_events_out_of_precision(self):
        def shot(event_id, start, end):
            return dict(event_id=event_id, event_type="SHOT_ATTEMPT", start_frame_id=start,
                        end_frame_id=end, status="CONFIRMED")

        reference = dict(source="fixture", first_frame_id=0, last_frame_id=100,
                         event_types=["SHOT_ATTEMPT"], coverage_intervals={"SHOT_ATTEMPT": [[10, 14], [15, 25], [75, 90]]},
                         events=[shot("R1", 12, 16), shot("R2", 40, 43)])
        events = [shot("E1", 13, 17), shot("E2", 75, 80), shot("E3", 39, 43),
                  shot("E4", 46, 48), shot("E5", 73, 76)]
        report = evaluate(events, reference)["per_type"]["SHOT_ATTEMPT"]
        self.assertEqual(report["exhaustive_frames"], 32)
        self.assertEqual(report["boundary_prediction_ids"], ["E5"])
        self.assertEqual(report["confirmed"]["precision"], .5)
        self.assertEqual(report["confirmed"]["recall"], 1.)
        match, = report["confirmed"]["matched_events"]
        self.assertEqual((match["start_error_frames"], match["end_error_frames"]), (1, 1))
        selected = report["selected_outside_exhaustive"]["confirmed"]
        self.assertEqual((selected["predicted"], selected["matched"], selected["recall"]), (2, 1, 1.))
        self.assertIsNone(selected["precision"])
        self.assertIsNone(selected["f1"])

        with self.assertRaisesRegex(ValueError, "cannot straddle"):
            evaluate(events, dict(reference, events=[shot("R3", 23, 27)]))
        with self.assertRaisesRegex(ValueError, "ordered, disjoint"):
            evaluate(events, dict(reference, coverage_intervals={"SHOT_ATTEMPT": [[10, 25], [25, 28]]}))
        with self.assertRaisesRegex(ValueError, "complete event coverage"):
            evaluate(events, dict(reference, box_score=dict(teams=[dict(team="A", points=0)])))

    def test_made_shot_reference_excludes_other_outcomes_from_scoring(self):
        made = dict(event_type="SHOT_ATTEMPT", outcome="MADE", start_frame_id=4, end_frame_id=8)
        reference = dict(source="fixture", event_types=["SHOT_ATTEMPT"], shot_outcome="MADE",
                         first_frame_id=0, last_frame_id=20, events=[dict(made, event_id="R1")])
        events = [
            dict(made, event_id="E1", status="REVIEW"),
            dict(made, event_id="E2", status="REVIEW", outcome="UNKNOWN"),
            dict(made, event_id="E3", status="CONFIRMED", outcome="MISSED"),
            dict(made, event_id="E4", status="CONFIRMED", start_frame_id=12, end_frame_id=16),
        ]
        result = evaluate(events, reference)
        self.assertEqual(result["shot_outcome"], "MADE")
        report = result["per_type"]["SHOT_ATTEMPT"]
        self.assertEqual(report["confirmed"]["precision"], 0)
        self.assertEqual(report["including_review"]["precision"], .5)
        self.assertEqual(report["including_review"]["recall"], 1)
        with self.assertRaisesRegex(ValueError, "outcome lies outside"):
            evaluate(events, dict(reference, shot_outcome="MISSED"))

    def test_review_coverage_is_separate_and_duplicates_are_false_positives(self):
        event = dict(event_type="SHOT_ATTEMPT", start_frame_id=4, end_frame_id=8)
        reference = dict(source="fixture", event_types=["SHOT_ATTEMPT"], first_frame_id=0, last_frame_id=10,
                         events=[dict(event, event_id="R1", team="B")])
        report = evaluate([dict(event, event_id="E1", status="REVIEW", team="B"),
                           dict(event, event_id="E2", status="REVIEW")], reference)["per_type"]["SHOT_ATTEMPT"]
        self.assertEqual(report["confirmed"]["recall"], 0)
        self.assertEqual(report["including_review"]["recall"], 1)
        self.assertEqual(report["including_review"]["precision"], .5)

    def test_player_coverage_counts_missed_events_and_matched_abstentions(self):
        shot = dict(event_type="SHOT_ATTEMPT", status="CONFIRMED")
        labels = [dict(shot, event_id=f"R{i}", start_frame_id=i*10, end_frame_id=i*10+2,
                       player_id=f"B#{i}") for i in range(4)]
        reference = dict(source="fixture", event_types=["SHOT_ATTEMPT"], first_frame_id=0,
                         last_frame_id=40, events=labels)
        events = [dict(label, event_id=f"E{i}", player_id=player)
                  for i, (label, player) in enumerate(zip(labels, ("B#0", "A#1", None)))]
        fields = evaluate(events, reference)["per_type"]["SHOT_ATTEMPT"]["confirmed"]["fields"]
        self.assertEqual(fields["player_id"], dict(reference_labeled=4, labeled=3, reported=2,
                                                   correct=1, coverage=.5, accuracy=.5))

    def test_reference_totals_preserve_unavailable_stats_and_exclude_review_and_boundary(self):
        event = dict(event_type="SHOT_ATTEMPT", start_frame_id=4, end_frame_id=8, team="B",
                     player_id="B#5", outcome="MADE", points=3)
        reference = dict(source="fixture", event_types=["SHOT_ATTEMPT"], first_frame_id=0, last_frame_id=10,
                         events=[dict(event, event_id="R1")],
                         box_score=dict(teams=[dict(team="B", points=3, free_throws_attempted=0)],
                                        players=[dict(team="B", player_id="B#5", points=3)]))
        events = [dict(event, event_id="E1", status="REVIEW"),
                  dict(event, event_id="E2", status="CONFIRMED", end_frame_id=12)]
        result = evaluate(events, reference)["box_score"]
        self.assertEqual(result["excluded_boundary_event_ids"], ["E2"])
        self.assertEqual([r["credited"] for r in result["teams"]], [0, None])
        self.assertEqual(result["players"][0]["signed_error"], -3)
        result = evaluate([dict(events[0], status="CONFIRMED")], reference)["box_score"]
        self.assertEqual(result["players"][0]["absolute_error"], 0)
        self.assertEqual(result["teams"][0]["credited"], 3)

    def test_scoped_totals_require_coverage_and_ignore_other_windows(self):
        shot = dict(event_type="SHOT_ATTEMPT", status="CONFIRMED", team="B", player_id="B#5",
                    outcome="MADE", points=3, start_frame_id=12, end_frame_id=14)
        turnover = dict(event_type="TURNOVER", status="CONFIRMED", team="B", player_id="B#5",
                        recipient_id="A#2", recipient_team="A", credit_steal=True,
                        review_source="manual", start_frame_id=32, end_frame_id=33)
        reference = dict(source="fixture", event_types=["SHOT_ATTEMPT", "TURNOVER"],
                         first_frame_id=0, last_frame_id=100, events=[],
                         coverage_intervals={"SHOT_ATTEMPT": [[10, 20]], "TURNOVER": [[30, 40]]},
                         scoped_box_score=dict(teams=[dict(team="B", points=3, turnovers=1),
                                                      dict(team="A", steals=1)],
                                               players=[dict(team="B", player_id="B#5", points=3,
                                                             turnovers=1, free_throws_attempted=0)]))
        events = [dict(shot, event_id="E1"), dict(turnover, event_id="E2"),
                  dict(shot, event_id="E3", start_frame_id=35, end_frame_id=37),
                  dict(shot, event_id="E4", start_frame_id=19, end_frame_id=23),
                  dict(shot, event_id="E5", status="REVIEW")]
        report = evaluate(events, reference)["scoped_box_score"]
        self.assertEqual(report["included_event_ids"], ["E1", "E2"])
        self.assertEqual(report["excluded_boundary_event_ids"], ["E4"])
        self.assertEqual([row["credited"] for row in report["teams"]], [3, 1, 1])
        self.assertEqual([row["credited"] for row in report["players"]], [3, 1, None])
        with self.assertRaisesRegex(ValueError, "contributing event type"):
            evaluate(events, dict(reference, coverage_intervals={"SHOT_ATTEMPT": [[10, 20]], "TURNOVER": []}))
