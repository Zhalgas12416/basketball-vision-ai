"""Regression checks for counterfactual possession scoring."""

import unittest

from evaluation.impact_noise import measure, perturb
from events.ball_player_association import features
from scripts.possession_evaluation import simulation


class ImpactNoiseTests(unittest.TestCase):
    def setUp(self):
        self.frames, self.labels = simulation("clean")
        for f in self.frames:
            self.labels[f["frame_id"]]["team"] = "A"
        self.ids = list(range(65))

    def test_random_and_block_removal_are_paired_and_reproducible(self):
        for case in ("random_gap", "block_gap"):
            rows, n = perturb(self.frames, self.ids, self.labels, case, 18, 2)
            repeat, _ = perturb(self.frames, self.ids, self.labels, case, 18, 2)
            self.assertEqual(n, 18)
            missing = [i for i, f in enumerate(rows) if not f["accepted"]]
            self.assertEqual(len(missing), 18)
            self.assertEqual(
                missing, [i for i, f in enumerate(repeat) if not f["accepted"]]
            )
            self.assertEqual(case == "block_gap", missing[-1] - missing[0] == 17)
            self.assertTrue(all(f["accepted"] for f in self.frames))

    def test_team_and_identity_are_scored_separately(self):
        baseline = measure(self.frames, self.labels)
        for case in ("team_flip", "id_switch"):
            rows, _ = perturb(self.frames, self.ids, self.labels, case, 18, 4)
            result = measure(features(rows), self.labels)
            if case == "team_flip":
                self.assertEqual(result["exact"], baseline["exact"])
                self.assertEqual(result["team_correct"], baseline["team_correct"] - 18)
            else:
                self.assertLess(result["exact"], result["team_correct"])
                self.assertGreater(result["wrong"], baseline["wrong"])
            self.assertEqual(measure(self.frames, self.labels), baseline)
