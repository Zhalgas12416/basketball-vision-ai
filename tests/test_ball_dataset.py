import unittest
from unittest.mock import patch

import numpy as np

from evaluation import ball_dataset as ds


class BallDatasetTests(unittest.TestCase):
    def test_native_offsets(self):
        for box in (
            [0, 0, 15, 20],
            [1900, 1060, 1920, 1080],
            [500, 200, 525, 224],
            [100, 10, 740, 650],
        ):
            x, y = ds.origin(box, "same")
            self.assertEqual([x, y], ds.origin(box, "same"))
            self.assertTrue(0 <= x <= 1280 and 0 <= y <= 440)
            self.assertTrue(
                x <= box[0] < box[2] <= x + 640 and y <= box[1] < box[3] <= y + 640
            )
        for box in ([0, 1, 0, 2], [0, -1, 4, 5], [0, 0, 641, 1], [1, 1, 2, 1081]):
            with self.assertRaises(ValueError):
                ds.origin(box, "k")

    def test_exclusions(self):
        for split in ("validation", "test"):
            self.assertEqual(ds.select({"split": split}, None, None), "held_out")
        row = {"split": "dev", "state": "occluded", "uncertain": "0"}
        self.assertEqual(ds.select(row, None, None), "occluded")
        row["state"] = "absent"
        self.assertEqual(ds.select(row, None, None), "unverified_absence")
        self.assertEqual(
            ds.select(row, None, {"xy": [10, 20], "reason": "rim", "reviewer": "a"}),
            (10, 20, None),
        )
        row["state"] = "partial"
        self.assertEqual(ds.select(row, {"decision": "uncertain"}, None), "uncertain")
        with self.assertRaises(ValueError):
            ds.select(row, None, None)

    def test_duplicate_guard(self):
        a = np.zeros((36, 64, 3), np.uint8)
        rows = [
            {"array_sha256": "abc", "split": "dev"},
            {"array_sha256": "def", "split": "dev"},
        ]
        with patch.object(ds, "frame", side_effect=[a, a + 1]):
            self.assertEqual(ds.duplicates(rows), [[0, 1, "near"]])
        rows[1]["split"] = "test"
        for key in ("abc", "def"):
            rows[1]["array_sha256"] = key
            with (
                patch.object(ds, "frame", return_value=a),
                self.assertRaises(ValueError),
            ):
                ds.duplicates(rows)

    def test_private_round_trip(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "out"
            dest.mkdir()
            for name in ("labels.csv", "reviews.json", "queue.json"):
                (root / name).write_bytes(b"{}")
            ds.write(
                root / "crop_review.json",
                {
                    "quarantine": ["c"],
                    "negatives": [
                        {
                            "array_sha256": "b",
                            "reason": "net",
                            "reviewer": "test",
                            "xy": [2, 3],
                        }
                    ],
                },
            )
            rows = [
                {
                    "state": state,
                    "source": "s",
                    "game": "0",
                    "source_pts": str(i),
                    "array_sha256": key,
                    "uncertain": "0",
                    "split": "dev",
                    "u": "10",
                    "v": "10",
                }
                for i, (state, key) in enumerate(
                    [("visible", "a"), ("absent", "b"), ("partial", "c")]
                )
            ]
            reviews = {
                i: {"decision": "accepted", "xyxy": [4, 3, 20, 40]} for i in (0, 2)
            }
            base = root / "arrays"
            base.mkdir()
            (base / "labels.csv").write_bytes(b"")
            (root / "split.json").write_bytes(b"{}")
            with (
                patch.object(ds, "WORK", root),
                patch.object(ds, "BASE", base),
                patch.object(
                    ds, "frame", return_value=np.zeros((1080, 1920, 3), np.uint8)
                ),
            ):
                ds.export(dest, rows, reviews, [])
                ds.verify(dest, rows, reviews)
                self.assertEqual(len(ds.read(dest / "manifest.json")["items"]), 2)
                reviews[0]["xyxy"] = [5, 3, 20, 40]
                with self.assertRaisesRegex(ValueError, "Box mismatch"):
                    ds.verify(dest, rows, reviews)
