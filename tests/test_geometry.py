"""Synthetic court and camera checks. No video or GPU required."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from geometry.court_homography import (
    estimate_homography,
    foot_points,
    invert_homography,
    project_points,
    reprojection_errors,
)


class ProjectionTests(unittest.TestCase):
    H = np.array([[100, 0, 0], [0, 100, 0], [0, 1, 1]])

    def test_lecture_example_uses_one_denominator_per_row(self):
        # A flat (2,) divisor would silently give (100, 25) and (100, 75).
        for scale in (1, 5, -1e-100, 1e100):
            pixels = project_points([[2, 1], [2, 3]], scale * self.H)
            self.assertEqual(pixels.dtype, np.float64)
            assert_allclose(pixels, [[100, 50], [50, 75]])

    def test_other_batch_sizes_and_inverse(self):
        for n in (0, 1, 4, 10):
            xy = np.arange(n * 2).reshape(n, 2)
            uv = project_points(xy, self.H)
            self.assertEqual(uv.shape, (n, 2))
            assert_allclose(project_points(uv, invert_homography(self.H)), xy,
                            atol=1e-10)

    def test_horizon_is_rejected_at_any_scale(self):
        for scale in (1, -1e-80):
            for y in (-1, -1 + 1e-14):
                with self.assertRaisesRegex(ValueError, "horizon"):
                    project_points([[2, 1], [2, y]], scale * self.H)

    def test_invalid_points_and_homographies(self):
        for points in ([1, 2], [[0, 1, 1]], [[1, np.nan]]):
            with self.assertRaises(ValueError):
                project_points(points, self.H)
        for bad in (np.eye(2), np.ones((3, 3)), np.diag([1, np.inf, 1])):
            with self.assertRaises(ValueError):
                invert_homography(bad)
            with self.assertRaises(ValueError):
                project_points([[1, 2]], bad)

    def test_error_in_destination_units_and_no_row_broadcasting(self):
        xy = [[2, 1], [2, 3]]
        assert_allclose(reprojection_errors(xy, [[103, 46], [50, 75]], self.H),
                        [5, 0], atol=1e-12)
        with self.assertRaises(ValueError):
            reprojection_errors(xy, [[100, 50]], self.H)

    def test_foot_points_use_box_bottom(self):
        boxes = [[1, 3, 10, 12], [20, 5, 40, 30]]
        assert_allclose(foot_points(boxes), [[5.5, 12], [30, 30]])
        for box in ([5, 1, 5, 12], [5, 2, 7, 1]):
            with self.assertRaises(ValueError):
                foot_points([box])


class CalibrationTests(unittest.TestCase):
    corners = np.array([[0., 0.], [28., 0.], [28., 15.], [0., 15.]])
    camera = np.array([[77., 20., 400.], [2., 85., 200.], [0.008, 0.023, 1.]])
    held_out = np.array([[14., 7.5], [6., 12.], [23., 4.]])

    def test_four_corners_predict_unseen_points_in_both_directions(self):
        image = project_points(self.corners, self.camera)
        expected = project_points(self.held_out, self.camera)
        H = estimate_homography(self.corners, image)
        assert_allclose(project_points(self.held_out, H), expected, atol=1e-9)
        reverse = estimate_homography(image, self.corners)
        assert_allclose(project_points(expected, reverse), self.held_out, atol=1e-9)

    def test_noisy_overdetermined_fit(self):
        # The first four lie on one sideline. The fit needs the other four.
        xy = np.array([[0, 0], [8, 0], [16, 0], [28, 0],
                       [0, 15], [14, 15], [28, 15], [28, 7.5]])
        jitter = np.random.default_rng(42).normal(0, 0.35, xy.shape)
        H = estimate_homography(xy, project_points(xy, self.camera) + jitter)
        actual = project_points(self.held_out, self.camera)
        errors = reprojection_errors(self.held_out, actual, H)
        self.assertLess(errors.max(), 1.0)

    def test_redundant_correspondences_do_not_identify_a_unique_map(self):
        xy = np.array([[0, 0], [2, 0], [4, 0], [6, 0], [0, 3]])
        with self.assertRaises(ValueError):
            estimate_homography(xy, project_points(xy, self.camera))

    def test_zero_bottom_right_coefficient(self):
        xy = self.corners + 1
        H = np.array([[2., 1., 4.], [0., 1., 2.], [0., 1., 0.]])
        fitted = estimate_homography(xy, project_points(xy, H))
        assert_allclose(project_points(self.held_out, fitted),
                        project_points(self.held_out, H), atol=1e-10)

    def test_bad_landmarks_rejected_on_either_side(self):
        for bad in (self.corners[:3], self.corners[[0, 0, 1, 2]],
                    [[0, 0], [1, 0], [2, 0], [3, 0]],
                    [[0, 0], [1, 0], [2, 0], [3, 1]],
                    [[0, 0], [1, 0], [2, 1], [np.nan, 2]]):
            for src, dst in ((bad, self.corners), (self.corners, bad)):
                with self.subTest(src=src, dst=dst), self.assertRaises(ValueError):
                    estimate_homography(src, dst)
        with self.assertRaises(ValueError):
            estimate_homography(self.corners[:3], self.corners[:3])
