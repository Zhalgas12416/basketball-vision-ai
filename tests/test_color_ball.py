"""Synthetic images in original RGB coordinates. No private video or weights."""

import unittest
from io import StringIO

from PIL import Image, ImageDraw

from adapters.ball_detector import merge_ball
from adapters.ball_evaluation import evaluate_ball
from adapters.base_tracker import Observation
from adapters.color_ball import load_color_ball
from adapters.video import VideoFrame


ROI = (20, 30, 200, 180)
WEAK = (70, 54, 42)


def frame(index, x=80, color=(81, 53, 44), radius=16):
    image = Image.new("RGB", (220, 205), "gray")
    if color:
        ImageDraw.Draw(image).ellipse(
            (x - radius, 90 - radius, x + radius - 1, 90 + radius - 1), color)
    return VideoFrame(index, index / 60, image)


class ColorBallTests(unittest.TestCase):
    def test_original_coordinates_on_noninteger_resize(self):
        detector = load_color_ball(ROI, diameter=40)
        obs, = detector("a", frame(12, radius=20))
        self.assertEqual((obs.frame_id, obs.timestamp_s, obs.source), (12, 0.2, "fallback"))
        for actual, expected in zip(obs.bbox_xyxy, (60, 70, 100, 110)):
            self.assertAlmostEqual(actual, expected, delta=3)

    def test_nearby_evidence_can_be_weaker_but_never_imputed(self):
        detector = load_color_ball(ROI)
        self.assertFalse(detector("a", frame(0, color=WEAK)))
        self.assertTrue(detector("a", frame(1)))
        self.assertTrue(detector("a", frame(2, x=86, color=WEAK)))
        self.assertFalse(detector("a", frame(3, x=155, color=WEAK)))
        self.assertFalse(detector("a", frame(4, color=None)))
        self.assertFalse(detector("a", frame(10, color=WEAK)))
        self.assertTrue(detector("a", frame(11, x=155)))
        self.assertFalse(detector("b", frame(12, x=155, color=WEAK)))

    def test_neutral_saturated_and_outside_crop_are_gaps(self):
        detector = load_color_ball(ROI)
        for sample in (frame(0, color=None), frame(1, color="red"), frame(2, x=2)):
            rows = merge_ball("a", sample.frame_id, sample.timestamp_s, detector("a", sample))
            self.assertEqual(rows[0].source, "missing")

    def test_bad_geometry_and_threshold(self):
        with self.assertRaises(ValueError):
            load_color_ball(ROI, 0)
        with self.assertRaises(ValueError):
            load_color_ball(ROI, threshold=1.01)
        with self.assertRaises(ValueError):
            load_color_ball((0, 0, 250, 180))("a", frame(1))


def labels(text):
    return StringIO("clip_id,frame_id,u,v\n" + text)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.rows = [Observation("a", i, i / 60, "basketball", (0, 0, 20, 20), "synthetic")
                     for i in range(3)]
        self.rows.extend(merge_ball("a", 3, 3 / 60, []))

    def test_boundary_misplacement_absence_and_gap(self):
        csv = labels("a,0,13,14\na,1,16,10\na,2,,\na,3,10,10")
        result = evaluate_ball(self.rows, csv, 5)
        self.assertEqual(result, {"visible": 3, "hits": 1, "misplaced": 1, "missing": 1,
                                  "absent": 1, "false_alarms": 1, "tolerance_px": 5,
                                  "median_detected_error_px": 5.5})

    def test_unlabelled_frames_are_ignored(self):
        result = evaluate_ball(self.rows, labels("a,3,,"))
        self.assertEqual(result["visible"], 0)
        self.assertEqual(result["false_alarms"], 0)
        self.assertIsNone(result["median_detected_error_px"])

    def test_wrong_clip_duplicate_and_invalid_rows_fail(self):
        for csv in ("b,0,10,10", "a,4,10,10", "a,0,10,10\na,0,10,10",
                    "a,0,nan,5", "a,0,,7", "a,0,", ""):
            with self.subTest(csv=csv), self.assertRaises(ValueError):
                evaluate_ball(self.rows, labels(csv))
        with self.assertRaises(ValueError):
            evaluate_ball(self.rows * 2, labels("a,0,10,10"))
