import unittest

from evaluation.event_replay import evaluate


class EventReplayTests(unittest.TestCase):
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
