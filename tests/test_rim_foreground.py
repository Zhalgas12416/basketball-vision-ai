import unittest

import numpy as np

from adapters.rim_foreground import RimGap, request_backfills, request_gaps, request_lateral_gaps


class RimForegroundTests(unittest.TestCase):
    def test_lateral_request_requires_a_registered_outside_exit(self):
        rim = [80, 44, 120, 56]
        camera = [dict(timestamp_s=i*.04, rim=rim, anchor_id="left") for i in range(9)]
        points = np.full((len(camera), 2), np.nan)
        points[0], points[-1] = (98, 25), (143, 72)
        accepted = np.isfinite(points).all(axis=1)
        camera[4]["rim"] = None
        self.assertEqual(request_lateral_gaps(camera, points, accepted, set()), [RimGap(0, 8, lateral=True)])
        self.assertEqual(request_lateral_gaps(camera, points, accepted, {3}), [])

        camera[5]["anchor_id"] = "right"
        self.assertEqual(request_lateral_gaps(camera, points, accepted, set()), [])
        camera[5]["anchor_id"] = "left"
        points[-1, 0] = 118
        self.assertEqual(request_lateral_gaps(camera, points, accepted, set()), [])

    def test_backfill_requires_a_following_observed_descent_in_the_same_view(self):
        rim = [80, 44, 120, 56]
        camera = [dict(timestamp_s=i*.04, rim=rim, anchor_id="left") for i in range(14)]
        points = np.full((len(camera), 2), np.nan)
        points[10], points[12] = (100, 64), (105, 76)
        accepted = np.isfinite(points).all(axis=1)
        request, = request_backfills(camera, points, accepted, set())
        self.assertEqual(request, RimGap(0, 10, one_sided=True))
        self.assertEqual(list(request.missing()), list(range(10)))
        self.assertEqual(request_backfills(camera, points, accepted, {8}), [])
        self.assertEqual(request_backfills(camera, points, accepted, set(), budget=0), [])
        points[12] = (105, 66)
        self.assertEqual(request_backfills(camera, points, accepted, set()), [])
        points[12] = (105, 76)
        camera[11]["anchor_id"] = "right"
        self.assertEqual(request_backfills(camera, points, accepted, set()), [])
        camera[11]["anchor_id"] = "left"
        points[9] = (95, 30)
        self.assertEqual(request_backfills(camera, points, accepted, set()), [])

    def test_lateral_request_keeps_intervening_observed_ball_positions(self):
        rim = [80, 44, 120, 56]
        camera = [dict(timestamp_s=i*.04, rim=rim, anchor_id="left") for i in range(9)]
        points = np.full((len(camera), 2), np.nan)
        points[0], points[5], points[8] = (98, 25), (125, 48), (143, 72)
        accepted = np.isfinite(points).all(axis=1)
        self.assertEqual(request_lateral_gaps(camera, points, accepted, set()), [RimGap(0, 8, lateral=True)])
        self.assertEqual(request_lateral_gaps(camera, points, accepted, {2}), [])
        for index in range(1, 8):
            points[index] = (125, 48)
            accepted[index] = True
        self.assertEqual(request_lateral_gaps(camera, points, accepted, set()), [])

    def test_requires_an_empty_gap_with_accepted_same_view_brackets(self):
        rim = [80, 44, 120, 56]
        camera = [dict(timestamp_s=i*.04, rim=rim, anchor_id="left") for i in range(6)]
        points = np.full((len(camera), 2), np.nan)
        points[0], points[-1] = (90, 35), (105, 61)
        accepted = [True, False, False, False, False, True]
        self.assertEqual(request_gaps(camera, points, accepted), [RimGap(0, 5)])
        self.assertEqual(request_gaps(camera, points, accepted, budget=0), [])
        self.assertEqual(request_gaps(camera, points, [*accepted[:-1], False]), [])
        camera[2]["anchor_id"] = "right"
        self.assertEqual(request_gaps(camera, points, accepted), [])
        camera[2]["anchor_id"] = "left"
        points[2] = [99, 49]
        self.assertEqual(request_gaps(camera, points, accepted), [])
