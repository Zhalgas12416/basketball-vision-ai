import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from evaluation import threshold_replay as tr


class ThresholdTests(unittest.TestCase):
    def test_current_only_and_ties(self):
        d = np.zeros((3, 6, 3))
        d[0, :2] = [[1, 2, 0.35], [4, 5, 0.35]]
        d[2, 4] = [2, 4, 0.91]
        self.assertEqual(tr.replay(d, 0.35), [[1, 2, 0.35], None, [2, 4, 0.91]])
        self.assertEqual(tr.replay(d[:2], 0.35), tr.replay(d, 0.35)[:2])
        for q in [0.049, 1.01, np.nan]:
            with self.assertRaises(ValueError):
                tr.replay(d, q)

    def test_stale_and_corrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.npz"
            d = np.zeros((1, 6, 3))
            tr.save_cache(path, "a", d)
            np.testing.assert_array_equal(tr.read_cache(path, "a", 1), d)
            with self.assertRaises(ValueError):
                tr.read_cache(path, "b", 1)
            with self.assertRaises(ValueError):
                tr.read_cache(path, "a", 2)
            with self.assertRaises(FileExistsError):
                tr.save_cache(path, "b", d)
            np.savez(path, candidates=d, key="a", checksum="wrong")
            with self.assertRaises(ValueError):
                tr.read_cache(path, "a", 1)

    def test_dependency_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "1").mkdir()
            path = root / "1/2.npy"
            path.write_bytes(b"a")
            model = root / "model"
            model.write_bytes(b"m")
            rows = [{"clip": "1", "frame": "2", "pts": "1"}]
            with patch.object(tr.basketball_yolox, "MODEL", model):
                original = tr.manifest(root, rows, False)
                path.write_bytes(b"b")
                self.assertNotEqual(original, tr.manifest(root, rows, False))
                path.write_bytes(b"a")
                model.write_bytes(b"n")
                self.assertNotEqual(original, tr.manifest(root, rows, False))
                with self.assertRaises(ValueError):
                    tr.manifest(root, rows * 2, False)

    def test_reference_path_and_sweep_agree(self):
        from evaluation.verify_threshold_replay import fresh

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "1").mkdir()
            rows = [
                {
                    "clip": "1",
                    "frame": str(i),
                    "state": "visible",
                    "u": "100",
                    "v": "120",
                    "diameter": "20",
                }
                for i in range(3)
            ]
            labels = {(r["clip"], r["frame"]): r for r in rows}
            d = np.zeros((3, 6, 3))
            d[0, 0] = [100, 120, 0.35]
            d[1, 2] = [1400, 120, 0.9]
            for i in range(3):
                np.save(root / "1" / f"{i}.npy", np.array([i]))

            def detect(image, roi):
                p = d[image[0], tr.pilot.TILES.index(roi)]
                return p.tolist() if p[2] else None

            for q in [0.05, 0.35, 0.5, 1.0]:
                points, metrics = fresh(detect, root, rows, labels, q)
                self.assertEqual(points, tr.replay(d, q))
                self.assertEqual(metrics, tr.experiment(rows, labels, d, q))
