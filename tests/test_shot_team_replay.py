import unittest

from evaluation.shot_team_replay import evaluate, stats, with_unchanged_originals


class ShotTeamReplayTest(unittest.TestCase):
    def test_counts_missing_and_unassigned_players_in_denominator(self):
        refs = {8: [{"subject": "1", "box": [0, 0, 10, 10]},
                    {"subject": "2", "box": [20, 20, 30, 30]},
                    {"subject": "6", "box": [40, 40, 50, 50]}]}
        rows = [{"frame_id": 8, "box": [0, 0, 10, 10], "team": "A", "reason": "fixture"},
                {"frame_id": 8, "box": [40, 40, 50, 50], "team": "UNKNOWN", "reason": "fixture"}]
        scored = stats(evaluate(rows, refs), False)
        self.assertEqual(scored["annotations"], 3)
        self.assertEqual(scored["matched"], 2)
        self.assertEqual(scored["assigned"], 1)
        self.assertEqual(scored["correct"], 1)

    def test_locked_orientation_exposes_a_global_label_swap(self):
        pairing = {
            (8, 1): {"reference": "A", "prediction": "B"},
            (8, 6): {"reference": "B", "prediction": "A"},
        }
        self.assertEqual(stats(pairing, False)["correct"], 0)
        self.assertEqual(stats(pairing, True)["correct"], 2)


    def test_protection_keeps_original_decision_on_same_box(self):
        original = {"frame_id": 3, "box": [0, 0, 12, 24], "team": "B"}
        substitute = dict(original, team="AMBIGUOUS")
        additional = {"frame_id": 3, "box": [20, 20, 35, 50], "team": "A"}
        amended = with_unchanged_originals([original], [substitute, additional])
        self.assertEqual(amended, [original, additional])
        self.assertIs(amended[0], original)
