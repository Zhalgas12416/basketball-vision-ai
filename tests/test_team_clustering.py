import unittest

import numpy as np

from identification.team_clustering import METHODS, distances, fit


class DiscoveryTests(unittest.TestCase):
    def test_all_methods_find_repeated_kits_without_changing_input(self):
        rng = np.random.default_rng(5)
        truth = np.array([[.1,.4], [.6,.3]])
        x = rng.normal(np.repeat(truth, 10, axis=0), .02)
        original = x.copy()
        for method in METHODS:
            with self.subTest(method=method):
                centers = fit(x, method)
                self.assertEqual(centers.shape, (2, 2))
                np.testing.assert_allclose(centers[centers[:, 0].argsort()], truth, atol=.04)
                np.testing.assert_array_equal(fit(x, method), centers)
        np.testing.assert_array_equal(x, original)

    def test_isolated_mascot_cannot_define_a_team(self):
        x = [[0.], [0.], [1.], [1.], [500.]]
        for method in ("extra", "robust", "density"):
            with self.subTest(method=method):
                np.testing.assert_allclose(np.sort(fit(x, method).ravel()), [0., 1.])

    def test_unsupported_or_collapsed(self):
        for method in METHODS:
            self.assertIsNone(fit(np.ones((6, 3)), method))
            self.assertIsNone(fit(np.empty((0, 3)), method))
            self.assertIsNone(fit([], method))
        with self.assertRaises(ValueError):
            fit([[np.nan], [1.], [2.], [3.]])
        with self.assertRaises(ValueError):
            fit([[1.]], "unsupported")

    def test_distances_and_singular_covariance(self):
        centers = np.eye(2)
        x = [[3., 0.], [0., 2.]]
        expected = [[2., np.sqrt(10.)], [np.sqrt(5.), 1.]]
        np.testing.assert_allclose(distances(x, centers), expected)
        for metric in ("cosine", "mahalanobis", "bhattacharyya"):
            with self.subTest(metric=metric):
                d = distances(x, centers, metric, samples=centers)
                self.assertTrue(np.isfinite(d).all())
                np.testing.assert_array_equal(d.argmin(axis=1), [0, 1])
        with self.assertRaises(ValueError):
            distances([[-.1, .3]], centers, "bhattacharyya")
        np.testing.assert_allclose(distances([[0., 0.]], centers, "cosine"), [[1., 1.]])
