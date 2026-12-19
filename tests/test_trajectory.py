"""Synthetic trajectories in the native image plane."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from configs.trajectory import METHODS
from geometry.trajectory import reconstruct


class TrajectoryTests(unittest.TestCase):
    def test_input_and_missing_rows(self):
        for method in METHODS:
            for n in (0, 5):
                out = reconstruct(np.arange(n), np.full((n, 2), np.nan), method)
                self.assertEqual(out["cov"].shape, (n, 2, 2))
                self.assertFalse(out["accepted"].any())
                assert_array_equal(out["provenance"], "MISSING")
                for key in ("xy", "velocity", "acceleration", "cov"):
                    self.assertTrue(np.isnan(out[key]).all())
        for bad in ([0, 0], [1, 0], [0, np.nan]):
            with self.assertRaises(ValueError):
                reconstruct(bad, np.zeros((2, 2)))

    def test_raw_and_linear_time_weights(self):
        t = [0, .03, .05, .10, .13]
        z = np.array([[np.nan]*2, [1, 1], [np.nan]*2, [8, 15], [np.nan]*2])
        original = z.copy()
        assert_allclose(reconstruct(t, z, "raw")["xy"], original)
        out = reconstruct(t, z, "linear")
        assert_allclose(out["xy"][2], [3, 5])
        assert_array_equal(out["provenance"], [
            "MISSING", "DETECTED", "INTERPOLATED", "DETECTED", "MISSING"])
        assert_allclose(original, z)

    def test_savgol_irregular_quadratic(self):
        t = np.array([0, .05, .08, .09, .13, .20, .21, .29])
        truth = np.column_stack((50*t, 300*t*t - 100*t + 4))
        z = truth.copy()
        z[4] = np.nan
        out = reconstruct(t, z, "savgol")
        assert_allclose(out["xy"], truth, atol=1e-9)
        assert_allclose(out["velocity"][:, 1], 600*t - 100, atol=1e-9)
        assert_allclose(out["acceleration"][:, 1], 600, atol=1e-9)

    def test_model_outliers_and_uncertainty(self):
        t = np.arange(20) / 30
        truth = np.column_stack((350*t, -120*t))
        z = truth.copy()
        z[10] += 1000
        z[11] = np.nan
        for method in ("cv", "ca", "rts", "hybrid"):
            out = reconstruct(t, z, method)
            assert_array_equal(out["accepted"][9:13], [True, False, False, True])
            assert_allclose(out["xy"][10:12], truth[10:12], atol=.5)
            self.assertTrue((np.linalg.eigvalsh(out["cov"]) > 0).all())
            self.assertEqual(out["provenance"][10],
                             "PREDICTED" if method in ("cv", "ca") else "INTERPOLATED")
            limited = reconstruct(t, z, method, max_std=1)
            self.assertTrue(np.isnan(limited["xy"][10:12]).all())

    def test_reset_does_not_leak_future_segment(self):
        t = np.arange(20) / 30
        z = np.column_stack((120*t, -240*t))
        z[8:16] = np.nan
        z[16:] += 1000
        for method in METHODS:
            out = reconstruct(t, z, method, max_gap=.15)
            self.assertTrue(np.isnan(out["xy"][12:16]).all())
            assert_allclose(out["xy"][16], z[16], atol=.5)
            self.assertLess(out["xy"][7, 0], 35)
        for method in ("rts", "hybrid"):
            short = z.copy()
            short[13:16] = [1500, 900]
            out = reconstruct(t, short, method, max_gap=.17, max_std=1000)
            self.assertLess(out["xy"][12, 0], 60)

    def test_no_extrapolation_from_one_observation(self):
        for method in METHODS:
            out = reconstruct([0, .03], [[12, 8], [np.nan]*2], method)
            self.assertEqual(out["provenance"][1], "MISSING")

    def test_hybrid_preserves_bounce(self):
        t = np.arange(21) / 30
        z = np.column_stack((150*t, 400 - 750*np.abs(t - t[10])))
        out = reconstruct(t, z, "hybrid")
        self.assertTrue(out["accepted"].all())
        assert_allclose(out["xy"], z, atol=.5)
