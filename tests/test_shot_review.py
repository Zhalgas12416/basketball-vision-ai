import unittest

import numpy as np

from experiments.shot_review import attempts, blobs, clock, events
from visualization.shot_queue import page


class Attempts(unittest.TestCase):
    def arc(self):
        return [
            [
                i,
                i / 30,
                "left",
                [[2 - 5 * i / 30, -2 + 2 * i / 30 + 6 * (i / 30) ** 2, 0.2]],
            ]
            for i in range(14)
        ]

    def test_descent_and_one_to_one_suppression(self):
        rows = events(attempts(self.arc()))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "REVIEW")
        self.assertGreaterEqual(rows[0]["support"], 7)
        self.assertIn(rows[0]["clip"], page(rows))
        self.assertEqual(clock(59.99), "01:00.0")

    def test_invalid_flights(self):
        for case in ("stationary", "cut", "gap", "outward", "ascending"):
            data = self.arc()
            for i, row in enumerate(data):
                if case == "stationary":
                    row[3] = [[0, -0.9, 0.2]]
                if case == "cut" and i == 7:
                    row[2] = "right"
                if case == "gap" and 4 <= i <= 10:
                    row[3] = []
                if case == "outward":
                    row[3][0][0] = 0.48 + 0.035 * i
                if case == "ascending":
                    row[3][0][1] = -i / 10
            self.assertFalse(attempts(data), case)

    def test_color_and_normalization(self):
        import cv2

        im = np.zeros((200, 200, 3), np.uint8)
        cv2.circle(im, (100, 50), 10, (40, 60, 140), -1)
        p = blobs(im, (80, 95, 120, 105))
        self.assertEqual(len(p), 1)
        np.testing.assert_allclose(p[0][:2], (0, -1.25))
        self.assertEqual(blobs(im[:, :, ::-1], (80, 95, 120, 105)), [])
