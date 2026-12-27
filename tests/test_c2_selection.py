import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from evaluation.c2_selection import check_boxes, choose, matched, scores, snapshot


class SelectionTests(unittest.TestCase):
    def test_native_bounds_and_confidence(self):
        check_boxes([[0, 0, 1280, 720, .5]], (1280, 720))
        for right, score in [(0, .9), (1281, .9), (20, .49), (20, np.nan)]:
            with self.assertRaises(ValueError):
                check_boxes([[0, 0, right, 10, score]], (1280, 720))

    def test_official_competes_and_half_iou_is_inclusive(self):
        truth = [dict(box=[0, 0, 10, 10], role="player"),
                 dict(box=[0, 0, 5, 10], role="referee")]
        pool = [[0, 0, 5, 10, .9]]
        self.assertEqual(matched(truth, pool), {})
        self.assertEqual(matched(truth[:1], pool), {0: 0})
        self.assertEqual(matched(truth[:1], pool * 2).keys(), {0})

    def test_neutral_blocks_preserve_intercept(self):
        model = dict(variant="combined", columns=list(range(35)), mean=[1.]*35,
                     scale=[1.]*35, weights=[.2]+[1.]*35)
        x = np.ones((3, 35))
        x[1, 0] = 2
        x[2, 13] = 2
        s = scores(model, x, [.5]*3)
        self.assertEqual(s["geometry"][0], s["geometry"][2])
        self.assertEqual(s["role"][0], s["role"][1])
        self.assertGreater(s["combined"][1], s["combined"][0])
        self.assertGreater(s["combined"][2], s["combined"][0])
        self.assertAlmostEqual(s["combined"][0], 1/(1+np.exp(-.2)))
        np.testing.assert_equal(s["confidence"], [.5]*3)

    def test_lock_respects_floor(self):
        rows = [dict(method="combined_0.5", recall=.95, player_precision=.67),
                dict(method="geometry_0.5", recall=.96, player_precision=.8)]
        self.assertIsNone(choose(rows, .6744))
        rows.append(dict(method="combined_0.6", recall=.85, player_precision=.6744))
        self.assertEqual(choose(rows, .6744), "combined_0.6")

    def test_cache_change_detected(self):
        with TemporaryDirectory() as temp:
            f = Path(temp) / "frame.json"
            f.write_text("[1]")
            pin = snapshot(f.parent)
            f.write_text("[2]")
            self.assertNotEqual(snapshot(f.parent), pin)
