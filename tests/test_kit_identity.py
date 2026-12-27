import unittest
from unittest.mock import patch

import numpy as np

from identification.kit_identity import refine
from scripts.kit_run import evaluate


def observation(i, track="t", jersey=None):
    return dict(clip_id="clip", frame_id=i, timestamp_s=i*.1, team="B",
                temp_track_id=track, player_id=jersey or track, live_id=track,
                x1=0, x2=80, y1=0, y2=220, provenance="DETECTED")


class KitTests(unittest.TestCase):
    def run_reads(self, rows, digits, repeat=False):
        parts = [np.full((220,80,3), 90 if repeat else 40+i*25, np.uint8)
                 for i in range(len(rows))]
        with patch("identification.kit_identity.read_light",
                   side_effect=[(d,.92,.1) for d in digits]):
            return refine(rows, parts)

    def test_offline_pair_keeps_live_and_original(self):
        rows = [observation(i) for i in range(3)]
        out = self.run_reads(rows, ["10", None, "10"])
        self.assertEqual([r["player_id"] for r in out], ["B#10"]*3)
        self.assertTrue(all(r["live_id"] == "t" for r in out))
        self.assertTrue(all(r["player_id"] == "t" for r in rows))

    def test_repeats_and_singles(self):
        rows = [observation(i) for i in range(4)]
        for values, repeat in [(["10"]*4,True), (["7"]*3+[None],False)]:
            out = self.run_reads(rows, values, repeat)
            self.assertFalse(any("#" in r["player_id"] for r in out))
        self.assertEqual(self.run_reads(rows, ["7"]*4)[0]["player_id"], "B#7")

    def test_teammate_overlap_and_propagation(self):
        rows = [observation(i) for i in range(4)]
        rows[1]["provenance"] = "PROPAGATED"
        rows.insert(3, observation(2, "other", "B#4"))
        out = self.run_reads(rows, ["10","10"])
        self.assertFalse(out[1]["kit_vote"])
        self.assertEqual(out[2]["player_id"], "t")
        self.assertEqual(out[3]["player_id"], "B#4")

    def test_reference_denominators(self):
        label = dict(observation(0), number="10", uncertainty="low", visibility="visible")
        metrics = evaluate([observation(0, jersey="B#10-2")], [label, dict(label, frame_id=1)])
        self.assertEqual(metrics["total"]["correct"], 1)
        self.assertEqual(metrics["total"]["missing_box"], 1)

    def test_jump_requires_local_support(self):
        rows = [observation(i) for i in range(4)]
        rows[0]["x1"], rows[0]["x2"] = 40, 120
        out = self.run_reads(rows, [None, "10", "10", "10"])
        self.assertEqual(out[0]["player_id"], "t")
        self.assertEqual(out[1]["player_id"], "B#10")

    def test_conflicting_pair_withheld(self):
        rows = [observation(i) for i in range(4)]
        out = self.run_reads(rows, ["10", "10", "10", "13"])
        self.assertTrue(all(r["player_id"] == "t" for r in out))
