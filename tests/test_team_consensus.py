import unittest

import numpy as np

from identification.team_consensus import classify


class TeamConsensusTests(unittest.TestCase):
    def setUp(self):
        self.navy = np.full((100, 50, 3), (80, 35, 10), np.uint8)
        self.white = np.full_like(self.navy, 190)
        self.green = self.white.copy()
        self.green[:, 20:28] = (40, 170, 60)
        self.rows = [dict(temp_track_id="t", timestamp_s=i*.03) for i in range(5)]

    def test_nearby_prediction_can_inherit_but_cannot_vote(self):
        self.rows[-1]["provenance"] = "PROPAGATED"
        self.assertEqual(classify(self.rows, [self.navy]*4+[self.green]), ["A"]*5)
        for row in self.rows[2:-1]:
            row["provenance"] = "PREDICTED"
        self.assertEqual(classify(self.rows, [self.green]*5), [None]*5)

    def test_white_needs_accent_and_mixed_votes_abstain(self):
        self.assertEqual(classify(self.rows, [self.white]*5), [None]*5)
        self.assertEqual(classify(self.rows, [self.green]*5), ["B"]*5)
        self.assertEqual(classify(self.rows, [self.green]*3+[self.navy]*2), [None]*5)

    def test_role_and_jersey_take_priority(self):
        self.rows[0].update(role="referee", team="B")
        self.rows[1].update(player_id="B#4-2")
        self.rows[2].update(team="B")
        self.assertEqual(classify(self.rows, [self.navy]*5), [None, "B", "B", None, None])

    def test_boundary_and_clip_isolation(self):
        self.rows[-1]["timestamp_s"] = .8
        self.rows[0]["clip_id"] = "other"
        self.assertEqual(classify(self.rows, [self.green]*5), [None, "B", "B", "B", None])
        with self.assertRaises(ValueError):
            classify(self.rows, [])
