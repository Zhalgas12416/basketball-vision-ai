"""Decode known YOLOX predictions without fetching model weights."""

from pathlib import Path
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from adapters import yolox
from adapters.video import VideoFrame


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.output = np.zeros((1, 8400, 85), np.float32)

    def decode(self):
        return list(yolox.decode(self.output, (1280, 800), (640, 400), 0.5, 0.35))

    def test_class_scores_nms_and_source_coordinates(self):
        # The first stride-8 row at column 5, row 8 spans one cell.
        for col, offset, score in ((5, .5, .9), (6, -.5, .8)):
            row = self.output[0, 80 * 8 + col]
            row[:6] = [offset, .5, 0, 0, .9, score]
        # Overlapping sports ball survives person suppression.
        ball = self.output[0, 80 * 8 + 7]
        ball[:5] = [-1.5, .5, 0, 0, .8]
        ball[37] = .5
        person, candidate = self.decode()
        self.assertEqual(person[0], "player")
        np.testing.assert_allclose(person[1], [80, 128, 96, 144])
        self.assertAlmostEqual(person[2], .81, places=6)  # float32 product
        self.assertEqual(candidate[0], "basketball")
        self.assertAlmostEqual(candidate[2], .4)

    def test_padding_wrong_class_and_weak_confidence(self):
        self.output[0, 79 * 80, :6] = [1, 0, 0, 0, .99, .95]
        self.output[0, 1, :7] = [0, 1, 0, 0, 1, .65, .8]
        self.output[0, 2, :6] = [0, 1, 0, 0, .4, 1]
        self.assertEqual(self.decode(), [])

    def test_reject_incompatible_export(self):
        self.output = self.output.swapaxes(1, 2)
        with self.assertRaises(ValueError):
            self.decode()

    def test_reject_unknown_weights_and_never_overwrite_them(self):
        with TemporaryDirectory() as root, patch.object(yolox, "MODEL", Path(root) / "model.onnx"):
            yolox.MODEL.write_bytes(b"different weights")
            with self.assertRaisesRegex(ValueError, "checksum"):
                yolox.fetch_model()
            self.assertEqual(yolox.MODEL.read_bytes(), b"different weights")

    @patch("adapters.yolox._network")
    def test_small_ball_crop_restores_source_coordinates(self, network):
        ball = self.output[0, 8 * 80 + 5]
        ball[:5] = [.5, .5, 0, 0, .86]
        ball[37] = .9
        network.return_value.forward.return_value = self.output
        frame = VideoFrame(3, .10, Image.new("RGB", (1280, 900)))
        detect = yolox.load_ball_roi([100, 200, 740, 840])
        row, = detect("test", frame)
        self.assertEqual(row.bbox_xyxy, (140, 264, 148, 272))
        self.assertEqual((row.frame_id, row.source), (3, "fallback"))
        with self.assertRaisesRegex(ValueError, "rectangle"):
            list(yolox.load_ball_roi([0, 0, 1500, 900])("test", frame))
