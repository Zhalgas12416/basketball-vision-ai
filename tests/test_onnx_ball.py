from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from adapters.ball_detector import merge_ball
from adapters.onnx_ball import load_ball_detector
from adapters.video import VideoFrame


class BallModelTests(unittest.TestCase):
    """Exercise real OpenCV preprocessing and decoding with a double for the network."""

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name, "test.onnx")
        self.path.touch()
        self.net = self.enterContext(patch("cv2.dnn.readNetFromONNX")).return_value
        self.net.getUnconnectedOutLayersNames.return_value = ("output0",)
        self.frame = VideoFrame(420, 7.0, Image.new("RGB", (80, 40), (255, 0, 32)))
        self.raw = np.zeros((1, 6, 21), dtype=np.float32)  # S=32, two classes
        self.net.forward.return_value = self.raw

    def test_letterbox_class_selection_and_clipped_edges(self):
        self.raw[0, :, 0] = [16, 16, 8, 8, .99, .95]   # another class wins
        self.raw[0, :, 1] = [16, 2, 8, 8, .10, .99]    # centered in padding
        self.raw[0, :, 2] = [2, 16, 8, 8, .10, .85]    # spans left boundary
        self.raw[0, :, 3] = [12, 12, 4, 4, .05, .75]
        detect = load_ball_detector(self.path, class_id=1, input_size=32)
        row, = detect("clip", self.frame)
        self.net.setPreferableTarget.assert_called_once_with(cv2.dnn.DNN_TARGET_CPU)
        blob, = self.net.setInput.call_args.args
        self.assertEqual(blob.shape, (1, 3, 32, 32))
        self.assertEqual(blob.dtype, np.float32)
        np.testing.assert_allclose(blob[0, :, 7, 0], 114 / 255)
        np.testing.assert_allclose(blob[0, :, 8, 0], [1, 0, 32 / 255])
        self.assertEqual(row.bbox_xyxy, (0, 10, 15, 30))
        self.assertEqual((row.frame_id, row.timestamp_s), (420, 7.0))
        self.assertEqual((row.source, row.label), ("fallback", "basketball"))
        self.assertAlmostEqual(row.confidence, 0.85)

    def test_portrait_odd_padding_and_threshold(self):
        frame = VideoFrame(4, 0.5, Image.new("RGB", (28, 70)))
        # 28x70 -> 13x32, pad by 9 on the left and 10 on the right.
        self.raw[0, :, 0] = [15.5, 16, 13, 32, .25, .1]
        detect = load_ball_detector(self.path, input_size=32)
        self.assertEqual(detect("clip", frame)[0].bbox_xyxy, (0, 0, 28, 70))
        rows = merge_ball("clip", 4, .5, [], lambda c, *_: detect(c, frame), min_confidence=.3)
        self.assertEqual(rows[0].source, "missing")

    def test_invalid_candidates_give_no_observation(self):
        self.raw[0, :, 0] = [16, 16, 0, 4, .98, .1]
        self.raw[0, :, 1] = [16, 16, 5, 900, .99, .1]
        self.assertEqual(load_ball_detector(self.path, input_size=32)("clip", self.frame), [])

    def test_incompatible_outputs_fail_clearly(self):
        detect = load_ball_detector(self.path, class_id=1, input_size=32)
        for raw in [self.raw[0], self.raw.transpose(0, 2, 1), self.raw[:, :5],
                    self.raw + np.nan, self.raw + 1.2]:
            self.net.forward.return_value = raw
            with self.subTest(shape=raw.shape), self.assertRaises(ValueError):
                detect("clip", self.frame)
        self.net.getUnconnectedOutLayersNames.return_value = ("out1", "out2")
        with self.assertRaises(ValueError):
            load_ball_detector(self.path)

    def test_invalid_arguments_and_missing_model(self):
        for kwargs in [{"input_size": 25}, {"class_id": -1}, {"class_id": 1.3}]:
            with self.assertRaises(ValueError):
                load_ball_detector(self.path, **kwargs)
        with self.assertRaises(FileNotFoundError):
            load_ball_detector(self.path.with_name("other.onnx"))
