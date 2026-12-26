import unittest

from evaluation.studio_frames import checked_rows
from evaluation.studio_sweep import group_data, metrics, select


class StudioSweepTests(unittest.TestCase):
    def test_consensus_and_cost(self):
        a, b, c = [10, 10, 0.8], [11, 11, 0.7], [99, 99, 0.9]
        hits = [None, a, None, c, b] + [None] * 4
        self.assertEqual(select(hits, "agreement", 0.5, [])[0], a)
        self.assertEqual(select(hits, "cascade", 0.5, []), (a, (0, 1, 2)))
        self.assertIsNone(select(hits, "tiles_change", 0.5, [False] * 9)[0])

    def test_no_diameter(self):
        row = {"state": "visible", "u": 10, "v": 10, "diameter": None}
        obs = ("0", "0", [[10, 10, 0.8]] + [None] * 8, [1] * 9)
        m = metrics([(row, obs, [])], "full", 0.35)
        self.assertEqual(m["tp"], 1)
        self.assertIsNone(m["median_diameters"])

    def test_leakage(self):
        rows = [
            {"source": "same", "clip": str(i), "split": s}
            for i, s in enumerate(("dev", "validation", "test"))
        ]
        with self.assertRaisesRegex(ValueError, "leakage"):
            group_data(rows, [None] * 3, [None] * 3)

    def test_incomplete(self):
        doc = {
            "schema": "basketball.ball.v1",
            "mode": "blind",
            "width": 1920,
            "height": 1080,
            "sha256": "a" * 64,
            "time_base": [1, 30],
            "stride": 1,
            "labels": {},
            "clips": [{"source_pts": [0], "targets": [0]}],
        }
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            checked_rows(doc)
