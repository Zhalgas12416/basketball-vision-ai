import unittest

import numpy as np

from adapters.active_player import decide, metric_court, perspective_support
from adapters.court_surface import court_support, floor_support
from adapters.player_cues import MotionSupport, uniform_support


class ActivePlayerTest(unittest.TestCase):
    def test_surface_boundary_and_unknown(self):
        rgb = np.zeros((240, 400, 3), np.uint8)
        boxes = [(10, 0, 30, 30), (200, 30, 250, 180)]
        self.assertEqual(floor_support(rgb, boxes), [None, None])
        rgb[110:220, :] = [50, 110, 210]
        self.assertEqual(floor_support(rgb, boxes), [0., 1.])

    def test_native_foot_projection(self):
        H = np.diag([.1, .1, 1.])
        boxes = [(10, 0, 30, 40), (270, 0, 290, 20), (90, 70, 130, 180)]
        self.assertEqual(court_support(H, (28, 15), boxes), [1., .5, 0.])
        self.assertEqual(court_support(None, None, boxes), [None]*3)

    def test_wrong_calibration_is_rejected(self):
        ref = dict(units="lane units", court_size=[3, 2])
        model = dict(reference=ref, image_to_court=np.eye(3))
        with self.assertRaises(ValueError):
            metric_court(model)
        ref.update(units="m", region=[1, 0, 2, 1])
        with self.assertRaises(ValueError):
            metric_court(model)

    def test_perspective(self):
        people = [(0, 100, 30, 200+i*30) for i in range(6)]
        self.assertEqual(perspective_support(people[:3], 480), [None]*3)
        scores = perspective_support(people+[(10, 260, 50, 300)], 480)
        self.assertLess(scores[-1], min(scores[:-1]))

    def test_motion_camera_pan_and_gap(self):
        m = MotionSupport()
        def observe(t, shifts):
            return m.update(t, list("abcd"), [(x, 0, x+20, 100) for x in shifts])
        self.assertEqual(observe(0, [0]*4), [None]*4)
        same = observe(.2, [20, 20, 20, 40])
        self.assertGreater(same[3], same[0])
        self.assertEqual(observe(1., [0]*4), [None]*4)

    def test_same_colour_more_consistent(self):
        rgb = np.full((100, 60, 3), [0, 20, 200], np.uint8)
        rgb[50:, 30:] = [200, 20, 0]
        a, b = uniform_support(rgb, [(0,0,30,100), (30,0,60,100)])
        self.assertGreater(a, b)

    def test_motion_rescue_and_missing_evidence(self):
        values = dict(scale=.1, floor=.1, perspective=.2, court=None, motion=None)
        self.assertFalse(decide(values)[1])
        self.assertTrue(decide(dict(values, motion=.8))[1])
        self.assertTrue(decide(dict(values, perspective=None, floor=None))[1])

    def test_static_boundary_and_motion(self):
        row = dict(scale=.6, floor=.9, perspective=.8, motion=None, court=0.)
        self.assertFalse(decide(row)[1])
        self.assertTrue(decide(dict(row, court=1.))[1])
        self.assertTrue(decide(dict(row, motion=.9))[1])

    def test_screening_metrics_use_source_height(self):
        from scripts.active_benchmark import summary
        row = dict(role="player", height=.20, scale=1., floor=.1, perspective=.2,
                   court=None, motion=None)
        counts = summary([row, dict(row, role="other", height=.06, scale=.1)])
        self.assertEqual(counts["height_rejected_player"], 0)
        self.assertEqual(counts["screen_rejected_other"], 1)
