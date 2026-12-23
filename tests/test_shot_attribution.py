import unittest

import numpy as np

from events.shot_attribution import _identity, flight_support, identity_rows, release_support
from identification.bright_jersey import read_bright_zero


class ShotAttributionTests(unittest.TestCase):
    def test_dark_reader_abstains_if_zero_is_open_or_has_a_neighboring_digit(self):
        crop = np.zeros((150, 90), dtype=np.uint8)
        crop[38:62, 43:56] = 240
        crop[41:59, 46:53] = 25
        self.assertIsNotNone(read_bright_zero(crop))

        open_ring = crop.copy()
        open_ring[46:52, 53:56] = 25
        self.assertIsNone(read_bright_zero(open_ring))
        crop[38:62, 35:40] = 240
        self.assertIsNone(read_bright_zero(crop))

    def test_dark_jersey_window_cannot_cross_a_team_change_or_track_gap(self):
        rows = [dict(timestamp_s=10 + i/10, team="A", segment=1) for i in range(31)]
        self.assertEqual(identity_rows(rows, rows[0], dark_zero=True), rows)
        self.assertNotIn(rows[-1], identity_rows(rows, rows[0]))
        crossed = [*rows[:20], dict(rows[20], team="B"), *rows[21:]]
        self.assertEqual(identity_rows(crossed, rows[0], dark_zero=True), rows[:20])
        self.assertEqual(identity_rows(rows[:20] + rows[21:], rows[0], dark_zero=True), rows[:20])

    def test_release_requires_one_consistent_track_with_three_observations(self):
        event = dict(team="B", timestamp_s=2.)
        balls = [dict(frame_id=i, timestamp_s=1+i*.05, accepted=True, raw_u=100., raw_v=v)
                 for i, v in enumerate((112., 108., 50.))]
        box = dict(x1=80., y1=100., x2=120., y2=200., team="B", segment=0)
        players = {i: {"D1": box} for i in range(3)}
        self.assertEqual(release_support(event, balls, players), ("D1", tuple(balls)))
        for rows in players.values():
            rows["D2"] = dict(box)
        self.assertIsNone(release_support(event, balls, players))
        for rows in players.values():
            del rows["D2"]
        players[2]["D1"] = dict(box, segment=1)
        self.assertIsNone(release_support(event, balls, players))
        players[2]["D1"] = box
        balls[0]["accepted"] = False
        self.assertIsNone(release_support(event, balls, players))

    def test_jersey_consensus_abstains_on_conflicts_and_dense_votes(self):
        crop_votes = [dict(digit="0", timestamp_s=i*.1) for i in range(4)]
        self.assertEqual(_identity([dict(persistent_id=None)], crop_votes, "B"), "B#0")
        self.assertIsNone(_identity([dict(persistent_id=None)], crop_votes[:3], "B"))
        self.assertIsNone(_identity([dict(persistent_id=None)], [*crop_votes, dict(digit="8", timestamp_s=.4)], "B"))
        self.assertIsNone(_identity([dict(persistent_id="B#8")], crop_votes, "B"))
        self.assertEqual(_identity([dict(persistent_id="B#8")], [], "B"), "B#8")

    def test_sustained_release_requires_a_continuous_upward_sequence(self):
        event = dict(team="B", timestamp_s=2.)
        balls = [dict(frame_id=i, timestamp_s=1+i*.04, accepted=True, raw_u=x, raw_v=y)
                 for i,(x,y) in enumerate(((100,100),(102,96),(118,84),(145,71)))]
        box = dict(x1=80., y1=100., x2=120., y2=200., team="B", segment=0)
        players = {i: {"D1": box} for i in range(4)}
        self.assertIsNone(release_support(event, balls, players))
        track, support = release_support(event, balls, players, sustained=True)
        self.assertEqual((track, [row["frame_id"] for row in support]), ("D1", [0,1,3]))
        balls[2]["raw_v"] = 183
        self.assertIsNone(release_support(event, balls, players, sustained=True))

    def test_observed_flight_requires_an_apex_with_no_large_gap_or_backtrack(self):
        rim = dict(kind="above_rim_descent", timestamp_s=1.2, ball_u=90., ball_v=40.)
        event = dict(evidence=[rim])
        balls = [dict(timestamp_s=i*.2, accepted=True, raw_u=50+i*6, raw_v=v)
                 for i,v in enumerate((50., 33., 19., 18., 21., 37.))]
        self.assertEqual(flight_support(event, balls, [balls[0]], 100.), balls)
        changed = [*balls[:3], dict(balls[3], raw_u=110), *balls[4:]]
        self.assertEqual(flight_support(event, changed, [balls[0]], 100.), [])
        self.assertEqual(flight_support(event, [*balls[:2], *balls[4:]], [balls[0]], 100.), [])
