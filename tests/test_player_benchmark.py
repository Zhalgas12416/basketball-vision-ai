import unittest
from unittest.mock import patch

from PIL import Image

from adapters.base_tracker import Observation
from adapters.video import VideoFrame
from adapters.yolox import detect_frames
from scripts.player_benchmark import score


def player(i, key):
    return Observation("clip", i, i*.2, "player", (0, 0, 20, 60), "yolox", .8, key)


def reference(i):
    return dict(frame_id=i, x1=0, y1=0, x2=20, y2=60, subject="one")


class PlayerBenchmarkTest(unittest.TestCase):
    def test_reacquisition_and_switch(self):
        tracks = [(0, [player(0, "a")]), (1, []), (2, [player(2, "b")]),
                  (3, [player(3, "b")])]
        result = score(tracks, [reference(i) for i in range(4)])
        self.assertEqual(result["matched"], 3)
        self.assertEqual(result["fragments"], 1)
        self.assertEqual(result["switches"], 1)
        self.assertEqual(result["stable_links"], 1)
        self.assertEqual(result["links"], 3)

    def test_one_box_cannot_count_twice(self):
        result = score([(0, [player(0, "x")])],
                       [reference(0), dict(reference(0), role="other")])
        self.assertEqual(result["matched"], 1)
        self.assertEqual(result["known_other"], 0)

    def test_detect_missing_frames_and_duplicates(self):
        with self.assertRaises(ValueError):
            score([], [reference(0)])
        with self.assertRaises(ValueError):
            score([(0, [player(0, "a")]*2)], [])

    @patch("adapters.yolox._network", return_value=None)
    @patch("adapters.yolox._infer")
    @patch("adapters.multiscale._view", return_value=[])
    def test_pipeline_keeps_ball_and_uses_existing_full_view(self, view, infer, network):
        frame = VideoFrame(1, .1, Image.new("RGB", (200, 200)))
        infer.return_value = [("player", [0, 0, 20, 60], .8),
                              ("player", [50, 50, 60, 70], .9),
                              ("basketball", [10, 10, 20, 20], .6)]
        _, rows = next(detect_frames([frame], "clip", player_views="tiles",
                                     player_height=(.12, .38)))
        self.assertEqual(view.call_count, 3)
        self.assertEqual([r.confidence for r in rows if r.label == "player"], [.8])
        self.assertEqual([r.confidence for r in rows if r.label == "basketball"], [.6])
