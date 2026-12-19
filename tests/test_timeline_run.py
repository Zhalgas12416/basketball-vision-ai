import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from adapters.base_tracker import Observation
from timeline_run import arrays, assemble, controls, join, reconstruct, write_csv


def frame(i, visible=True):
    player = Observation("clip", i, i/60, "player", (10, 10, 50, 110),
                         "synthetic", 1., "A#8")
    ball = Observation("clip", i, i/60, "basketball", (28, 44, 32, 48),
                       "synthetic", 1.) if visible else Observation(
                           "clip", i, i/60, "basketball", None, "missing")
    return [player], ball


class TimelineTests(unittest.TestCase):
    def test_gap_ca_preserves_sensor_coordinates_and_noise(self):
        z = np.array([[30, 30], [31, 29], [35, 32], [np.nan, np.nan]])
        result = reconstruct(np.arange(4)/60, z, "gap_ca", sigma=3)
        np.testing.assert_equal(result["xy"][:3], z[:3])
        np.testing.assert_equal(result["cov"][2], 9*np.eye(2))
        self.assertEqual(result["provenance"][-1], "PREDICTED")
        self.assertFalse(result["accepted"][-1])

    def test_raw_keeps_gaps_and_empty_player_frame(self):
        seq = [([], frame(0, False)[1]), frame(1)]
        t, z = arrays(seq)
        self.assertTrue(np.isnan(z[0]).all())
        np.testing.assert_equal(z[1], [30, 46])
        timeline, balls, flat = assemble(seq, [dict(frame_id=1, player_id="A#8")],
                                         {}, z, reconstruct(t, z, "raw"))
        self.assertIsNone(balls[0]["u"])
        self.assertEqual([r["raw_state"] for r in timeline], [r["state"] for r in timeline])
        with TemporaryDirectory() as folder:
            path = Path(folder)/"table.csv"
            write_csv(path, flat)
            self.assertEqual(len(path.read_text().splitlines()), 3)

    def test_forecasts_cannot_lock_or_extend_control_indefinitely(self):
        for n in (0, 4, 6):
            seq = [frame(i, i < n) for i in range(n+6)]
            rows = [dict(timestamp_s=i/60, accepted=i < n, u=30, v=46,
                         raw_u=30, raw_v=46, cov_uu=1, cov_vv=1) for i in range(len(seq))]
            states = list(controls(seq, rows, {"A#8": "A"}))
            self.assertEqual(states[n]["state"], "CONTROL_GRACE" if n == 6 else "MISSING")
            self.assertIsNone(states[-1]["controller"])
            rows[n]["cov_uu"] = 10000
            self.assertIsNone(list(controls(seq, rows, {}))[n]["controller"])

    def test_identity_misalignment_and_duplicate(self):
        model = {"reference": {"frame_id": 0, "region": [0, 0, 1, 1]}}
        with TemporaryDirectory() as folder, patch("timeline_run.aligned_frames", return_value=[frame(0)]):
            path = Path(folder)
            for count, msg in [(1, "misaligned"), (2, "Non-unique")]:
                (path/"identities.csv").write_text(
                    "frame_id,timestamp_s,temp_track_id,player_id\n"+"0,0.1,D2,A#8\n"*count)
                with self.assertRaisesRegex(ValueError, msg):
                    join(path, path, model)
