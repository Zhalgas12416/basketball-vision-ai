import unittest

import numpy as np

from identification.team_temporal import Temporal, align


class TemporalTests(unittest.TestCase):
    def test_recovery_across_methods(self):
        for method in Temporal.METHODS:
            with self.subTest(method=method):
                model = Temporal(method)
                self.assertGreater(model.update("x", 0., 1.)[0], .5)
                for step in range(1, 10):
                    p, reason = model.update("x", step*.2, .1)
                    if step == 1:
                        self.assertEqual(reason, "contradiction")
                self.assertLess(p, .5)

    def test_decay_uses_time_since_evidence(self):
        model = Temporal(half_life_s=.2)
        model.update(5, 1., .9)
        self.assertAlmostEqual(model.update(5, 1.2, None)[0], .7)
        self.assertAlmostEqual(model.update(5, 1.4, .9, quality=0.)[0], .6)
        self.assertEqual(model.update(5, 1.61, None), (None, "expired"))
        self.assertAlmostEqual(model.update(5, 1.62, .05)[0], .05)

    def test_interleaved_keys_and_gap(self):
        model = Temporal("weighted")
        model.update("a", 0., .1)
        model.update("b", 0., .9)
        self.assertLess(model.update("a", .3, .95, quality=.1)[0], .2)
        self.assertGreater(model.update("b", .3, .9)[0], .8)
        p, reason = model.update("a", 1.1, .9)
        self.assertEqual(reason, "reacquired")
        self.assertAlmostEqual(p, .9)

    def test_conflict_and_weak_initial_read(self):
        model = Temporal("majority")
        model.update("a", 0., .1)
        self.assertEqual(model.update("a", .1, .9)[0], .5)
        self.assertAlmostEqual(Temporal().update(1, 0., 1., .1)[0], .55)
        self.assertIsNone(Temporal().update(1, 0., .5)[0])

    def test_raw_no_interpolation(self):
        model = Temporal("raw")
        model.update("x", 0., .6)
        self.assertEqual(model.update("x", .1, .3)[0], .3)
        self.assertIsNone(model.update("x", .2, None)[0])

    def test_invalid_time_and_quality(self):
        model = Temporal()
        model.update(1, 2., None)
        for t, p, q in [(2., .3, 1.), (1., .2, 1.), (3., float("nan"), .4), (3., .3, -1.)]:
            with self.assertRaises(ValueError):
                model.update(1, t, p, q)

    def test_prototypes_survive_swaps_collapse_and_drift(self):
        old = np.array([[0., 1.], [1., 0.]])
        new = np.array([[1., .1], [.2, .9]])
        np.testing.assert_allclose(align(old, new), new[::-1])
        for unsafe in (old+1., np.full_like(old, .5), old*.2, old*np.nan):
            np.testing.assert_array_equal(align(old, unsafe), old)
        with self.assertRaises(ValueError):
            align(old, np.ones((3, 2)))
