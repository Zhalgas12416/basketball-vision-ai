import unittest

from evaluation.role_detector_expansion import additions
from evaluation.team_detector_rescue import expanded_rows, paired_counts, score_mapping


class DetectorRescueTest(unittest.TestCase):
    def test_filters_duplicate_proposals_without_replacing_full_box(self):
        original = [{"box": [0., 0., 10., 30.], "confidence": .60}]
        result = additions([[1., 1., 11., 31., .95], [50., 0., 60., 30., .70]], original, .50)
        self.assertEqual(result, [[50., 0., 60., 30., .70]])
        self.assertEqual(original[0]["box"], [0., 0., 10., 30.])

    def test_low_role_supplement_stays_unassigned_after_rematch(self):
        truth = {("game", 1): [("player", [0, 0, 10, 30], {"team": "B"}),
                                ("referee", [50, 0, 60, 30], None)]}
        row = dict(clip_id="game", frame_id=1, temp_track_id="original", box=[0, 0, 10, 30],
                   truth_index=0, team="B")
        box = dict(box=[50, 0, 60, 30], confidence=.8, guard_score=.49, team="A")
        original = score_mapping([row], truth, {})
        expanded = expanded_rows(truth, {("game", 1): [row]}, {("game", 1): [box]}, .3, .5)
        self.assertEqual(expanded[0]["team"], "B")
        self.assertEqual(expanded[1]["team"], "AMBIGUOUS")
        counts = paired_counts(truth, original, score_mapping(expanded, truth, {}))["total"]
        self.assertEqual(counts["referee_assignments_added"], 0)

    def test_counts_lost_assignment_even_when_previous_label_was_wrong(self):
        truth = {("game", 1): [("player", [0, 0, 10, 30], {"team": "B"})]}
        key = ("game", 1, 0)
        result = paired_counts(truth, {key: ("player", False, True)}, {key: ("player", False, False)})
        self.assertEqual(result["total"]["player_assignments_lost"], 1)
        self.assertEqual(result["total"]["player_matches_lost"], 0)
        self.assertEqual(result["total"]["correct_lost"], 0)
