import unittest

from evaluation.event_replay import evaluate


class EventReplayTests(unittest.TestCase):
    def test_review_coverage_is_separate_and_duplicates_are_false_positives(self):
        event = dict(event_type="SHOT_ATTEMPT", start_frame_id=4, end_frame_id=8)
        reference = dict(source="fixture", event_types=["SHOT_ATTEMPT"], first_frame_id=0, last_frame_id=10,
                         events=[dict(event, event_id="R1", team="B")])
        report = evaluate([dict(event, event_id="E1", status="REVIEW", team="B"),
                           dict(event, event_id="E2", status="REVIEW")], reference)["per_type"]["SHOT_ATTEMPT"]
        self.assertEqual(report["confirmed"]["recall"], 0)
        self.assertEqual(report["including_review"]["recall"], 1)
        self.assertEqual(report["including_review"]["precision"], .5)
