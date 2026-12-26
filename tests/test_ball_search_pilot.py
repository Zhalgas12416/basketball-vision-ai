import unittest

import numpy as np

from evaluation.ball_search_pilot import TILES, Search, crop
from evaluation.ball_search_score import score


class BallSearchPilotTests(unittest.TestCase):
    image = np.zeros((1080, 1920, 3), np.uint8)

    def test_crop_limits(self):
        self.assertEqual(crop(np.array([-9, -50]), 640), (0, 0, 640))
        self.assertEqual(crop(np.array([2000, 1200]), 640), (1280, 440, 640))

    def test_lost_reacquires_without_inventing_positions(self):
        search = Search("kalman")
        search.step(self.image, 0, lambda roi: [150, 150, 0.8])
        for i in range(1, 5):
            hit, rois, _, state = search.step(self.image, i / 30, lambda roi: None)
            self.assertIsNone(hit)
            self.assertEqual(len(rois), 1)
        hit, rois, _, state = search.step(
            self.image,
            5 / 30,
            lambda roi: [1700, 800, 0.8] if roi == TILES[-1] else None,
        )
        self.assertEqual(rois, TILES)
        self.assertEqual(hit[0], 1700)
        self.assertEqual(state, "lost")

    def test_revalidation_after_wrong_seed(self):
        search = Search("gate")
        search.step(self.image, 0, lambda roi: [300, 300, 0.9])
        hit, _, reasons, _ = search.step(self.image, 0.03, lambda roi: [600, 600, 0.95])
        self.assertIsNone(hit)
        self.assertIn("innovation", reasons)
        hit, *_ = search.step(self.image, 0.2, lambda roi: [600, 600, 0.95])
        self.assertEqual(hit[0], 600)

    def test_absent_wrong_and_unresolved(self):
        rows = [
            {
                "clip": "a",
                "frame": i,
                "best": [200, 200, 0.8],
                "regions": TILES,
                "ms": 0,
            }
            for i in range(4)
        ]
        labels = {
            ("a", i): {"state": s, "u": 50, "v": 50, "diameter": 20}
            for i, s in enumerate(["visible", "partial", "absent", "unresolved"])
        }
        m = score(rows, labels)
        self.assertEqual(
            (m["fp"], m["fn"], m["negative_fp"], m["max_gap"]), (3, 2, 1, 2)
        )

    def test_static_veto_also_rejects_a_stationary_true_ball(self):
        search = Search("change")

        def true_ball(roi):
            return (
                [300, 300, 0.9]
                if roi[0] <= 300 < roi[0] + roi[2] and roi[1] <= 300 < roi[1] + roi[2]
                else None
            )

        self.assertIsNotNone(search.step(self.image, 0, true_ball)[0])
        hit, _, reasons, _ = search.step(self.image, 1 / 30, true_ball)
        self.assertIsNone(hit)
        self.assertIn("static", reasons)

    def test_moving_reacquisition_after_gaps(self):
        for gap in (3, 6, 12):
            for mode in ("kalman", "change"):
                with self.subTest(mode=mode, gap=gap):
                    search = Search(mode)
                    search.step(self.image, 0, lambda r: [100, 100, 0.8])
                    for i in range(1, gap + 1):
                        self.assertIsNone(
                            search.step(self.image, i / 30, lambda r: None)[0]
                        )
                    delays = []
                    for i in range(1, 4):
                        image = self.image.copy()
                        image[775:825, 1675:1725] = 255 if i % 2 else 100
                        best, *_ = search.step(
                            image,
                            (i + gap) / 30,
                            lambda r: [1700, 800, 0.8] if r == TILES[-1] else None,
                        )
                        if best:
                            delays.append(i - 1)
                            break
                    self.assertEqual(delays, [1 if gap == 3 else 0])
