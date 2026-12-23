import unittest

import numpy as np

from adapters.launch_foreground import _interior_forecast


class LaunchForegroundTests(unittest.TestCase):
    def test_interior_search_requires_a_bracketed_apex_in_the_same_view(self):
        times = (.8, .88, .96, 1.05, 1.2, 1.4, 1.52, 1.6, 1.64)
        measured = {0, 1, 2, 6, 7, 8}
        balls = [dict(frame_id=i, timestamp_s=t, accepted=i in measured,
                      raw_u=30*t if i in measured else None,
                      raw_v=40+100*(t-1.24)**2 if i in measured else None)
                 for i, t in enumerate(times)]
        geometry = {i: {"anchor_id": "left"} for i in range(len(times))}
        matrices = {i: np.eye(3) for i in geometry}
        event = dict(timestamp_s=1.52, evidence=[dict(kind="last_observed_above_rim", timestamp_s=1.64)])
        _, bounds = _interior_forecast(event, balls, geometry, matrices)
        self.assertEqual(bounds, (.96, 1.52))
        geometry[4]["anchor_id"] = "right"
        self.assertIsNone(_interior_forecast(event, balls, geometry, matrices))
        geometry[4]["anchor_id"] = "left"
        balls[4]["raw_u"] = 29.
        self.assertIsNone(_interior_forecast(event, balls, geometry, matrices))
        balls[4]["raw_u"] = None
        for i in measured:
            balls[i]["raw_v"] = 100-12*times[i]+times[i]**2
        self.assertIsNone(_interior_forecast(event, balls, geometry, matrices))
