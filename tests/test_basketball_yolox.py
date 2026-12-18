"""Test the gap detector offline without downloading a neural network."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from adapters import basketball_yolox as model
from adapters.video import VideoFrame
from main import arguments


class BasketballTests(unittest.TestCase):
    def setUp(self):
        self.roi = (20, 10, 340, 170)
        self.raw = np.zeros((1, 8400, 15), dtype=np.float32)
        self.raw[0, 0, :6] = [200, 100, 40, 20, .9, .5]

    def test_score_class_padding_and_source_offset(self):
        self.raw[0, 1, :7] = [120, 120, 40, 20, 1, .8, .9]  # separate class
        self.raw[0, 2, :6] = [200, 320, 40, 20, 1, .95]    # padding
        box, score = model.decode(self.raw, self.roi, (640, 320), .35)
        np.testing.assert_allclose(box, (110, 55, 130, 65))
        self.assertAlmostEqual(score, .45)
        self.assertIsNone(model.decode(self.raw, self.roi, (640, 320), .46))

    def test_bad_output_rejected(self):
        with self.assertRaises(ValueError):
            model.decode(self.raw.transpose(0, 2, 1), self.roi, (640, 320), .35)
        self.raw[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            model.decode(self.raw, self.roi, (640, 320), .35)

    def test_corrupt_file_rejected(self):
        with TemporaryDirectory() as folder, patch.object(model, "MODEL", Path(folder) / "bad.onnx"):
            model.MODEL.write_bytes(b"partial")
            with self.assertRaisesRegex(ValueError, "checksum"):
                model.load_specialist(self.roi, .35)

    def test_run_only_after_color_miss(self):
        frame = VideoFrame(42, .7, Image.new("RGB", (360, 180), (18, 25, 33)))
        first = Mock(side_effect=[["accepted"], []])
        counts = {"calls": 0, "boxes": 0}
        with patch.object(model, "verify_model"), patch("cv2.dnn.readNetFromONNX") as load:
            net = load.return_value
            net.forward.return_value = self.raw
            detect = model.load_specialist(self.roi, .35, color_filter=first, counts=counts)
            self.assertEqual(detect("court", frame), ["accepted"])
            net.forward.assert_not_called()
            row, = detect("court", frame)
            net.forward.assert_called_once()
            blob, = net.setInput.call_args.args
            self.assertEqual(blob.shape, (1, 3, 640, 640))
            np.testing.assert_array_equal(blob[0, :, 0, 0], (33, 25, 18))
            np.testing.assert_array_equal(blob[0, :, 320, 0], (114, 114, 114))
            self.assertEqual((row.frame_id, row.source, row.timestamp_s), (42, "fallback", .7))
            self.assertEqual(counts, {"calls": 1, "boxes": 1})

    def test_cli_allows_color_then_specialist(self):
        region = list(map(str, self.roi))
        args = arguments().parse_args(["track", "clip.mov", "marks.json", "--end", "17",
                                       "--out", "trial", "--ball-color-roi", *region,
                                       "--specialist-roi", *region])
        self.assertEqual(args.ball_color_roi, args.specialist_roi)

    def test_moving_detector_keeps_network_and_translates_box(self):
        with patch.object(model, "verify_model"), patch("cv2.dnn.readNetFromONNX") as load:
            load.return_value.forward.return_value = self.raw
            detect = model.load_specialist(self.roi, .35)
            image = Image.new("RGB", (500, 300))
            first, = detect("court", VideoFrame(0, 0.0, image, self.roi))
            second, = detect("court", VideoFrame(1, .03, image, (120, 50, 440, 210)))
            np.testing.assert_allclose(np.subtract(second.bbox_xyxy, first.bbox_xyxy), (100, 40, 100, 40))
            load.assert_called_once()
