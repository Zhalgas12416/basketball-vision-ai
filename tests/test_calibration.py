import unittest

import numpy as np

from configs.demo import demo_inputs
from geometry.calibration import fit_calibration


class CalibrationInputTests(unittest.TestCase):
    def setUp(self):
        self.spec, _ = demo_inputs()
        self.points = self.spec["landmarks"]

    def test_held_out_error_does_not_change_the_fit(self):
        check = self.points.pop()
        fit = fit_calibration(self.spec)
        self.assertIsNone(fit["check_rms_px"])
        # The true centre is (480, 300). Offset only the held-out observation.
        self.points.append(dict(check, uv=[483, 304]))
        model = fit_calibration(self.spec)
        np.testing.assert_allclose(model["court_to_image"], fit["court_to_image"])
        self.assertLess(model["fit_rms_px"], 1e-8)
        self.assertAlmostEqual(model["check_rms_px"], 5.0)
        self.assertTrue(model["residuals"][-1]["check"])
        self.assertGreater(model["residuals"][-1]["error_floor"], 0)

    def test_check_points_cannot_fill_missing_constraints(self):
        self.points[0]["check"] = True
        with self.assertRaises(ValueError):
            fit_calibration(self.spec)

    def test_bad_reference_metadata(self):
        for change in ({"clip_id": ""}, {"frame_id": -1}, {"timestamp_s": float("nan")},
                       {"image_size": [960.5, 600]}, {"units": " "}, {"court_size": [0, 1]},
                       {"region": [4, 4, 1, 2]}, {"region": [0, 0, 29, 15]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                fit_calibration({**self.spec, **change})

    def test_bad_landmark_and_duplicate_check_point(self):
        original = self.points[-1]
        for change in ({"xy": [1, 16]}, {"uv": [960, 0]}, {"uv": [0, 600]},
                       {"xy": [0, 0]}, {"uv": [60, 525]}, {"check": "false"}):
            self.points[-1] = {**original, **change}
            with self.subTest(change=change), self.assertRaises(ValueError):
                fit_calibration(self.spec)

    def test_crossed_corners(self):
        a, b = self.points[:2]
        a["uv"], b["uv"] = b["uv"], a["uv"]
        with self.assertRaisesRegex(ValueError, "horizon"):
            fit_calibration(self.spec)
