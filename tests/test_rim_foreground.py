import unittest

import numpy as np

from adapters.rim_foreground import RimGap, request_gaps


class RimForegroundTests(unittest.TestCase):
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
