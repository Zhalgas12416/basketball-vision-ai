import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from evaluation import nms_scale as study


class ScaleTests(unittest.TestCase):
    def test_soft_suppression_reorders_and_does_not_mutate(self):
        boxes = np.array(
            [[0, 0, 20, 20, 0.9], [1, 0, 21, 20, 0.8], [30, 0, 50, 20, 0.7]]
        )
        before = boxes.copy()
        for method in ("linear", "gaussian"):
            selected = study.soft(boxes, method, 0.5, 0.5)
            self.assertEqual([p[4] for p in selected], [0.9, 0.7])
        np.testing.assert_array_equal(boxes, before)

    def test_restore_full_after_rejecting_crop(self):
        full = [[0, 0, 10, 10, 0.6]]
        extra = [[0, 0, 11, 10, 0.7], [30, 0, 40, 10, 0.95]]
        result = study.retained(full, extra, 0.8)
        self.assertEqual(result, [extra[1], full[0]])
        self.assertEqual(study.retained([], [], 0.8), [])

    def test_accounting(self):
        r = {
            "size": [1280, 720],
            "truth": [
                {"role": "player", "box": [0, 0, 40, 90]},
                {"role": "referee", "box": [50, 0, 90, 160]},
            ],
        }
        c = study.evaluate(
            r, [[0, 0, 40, 90, 0.9], [50, 0, 90, 160, 0.8], [0, 0, 41, 90, 0.7]]
        )
        self.assertEqual(c["small_matches"], 1)
        self.assertEqual(c["referee_matches"], 1)
        self.assertEqual(c["duplicate"], 1)
        self.assertEqual(c["unmatched"], 1)

    def test_empty_views(self):
        with (
            patch.object(study.yolox, "_infer", return_value=[]),
            patch.object(study.multiscale, "_view", return_value=[]),
        ):
            rows = list(study.views(None, Image.new("RGB", (800, 600))))
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(not b for _, b, _ in rows))

    def test_paired_games(self):
        with TemporaryDirectory() as folder:
            file = Path(folder) / "counts.csv"
            file.write_text(
                "method,game,matched,players,proposals,small_hits,small,crowded_hits,crowded\nfull,a,1,2,2,0,1,0,0\nother,a,2,2,2,1,1,0,0\n"
            )
            change = study.intervals(file, "full", 731)["other"]
            self.assertEqual(change["recall"], [0.5, 0.5])
            self.assertIsNone(change["crowded"])
