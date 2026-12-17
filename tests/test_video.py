"""Exercise the real FFmpeg decoder on small, temporary, lossless clips."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from adapters.video import iter_frames, read_reference


class VideoTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        # GIF lets us encode deliberately irregular frame durations without a CLI.
        self.path = Path(folder.name) / "irregular times.gif"
        frames = [Image.new("RGB", (32, 24), (i * 49, 20, 80)) for i in range(4)]
        frames[0].save(self.path, save_all=True, append_images=frames[1:],
                       duration=[80, 120, 40, 40])

    def test_variable_timing_and_preserved_ids(self):
        frames = list(iter_frames(self.path))
        self.assertEqual([f.timestamp_s for f in frames], [0, 0.08, 0.20, 0.24])
        sampled = list(iter_frames(self.path, 0.07, 0.25, every=2))
        self.assertEqual([f.frame_id for f in sampled], [1, 3])
        self.assertEqual(sampled[0].image.getpixel((0, 0)), (49, 20, 80))

    def test_half_open_interval_and_reference(self):
        selected = list(iter_frames(self.path, 0.08, 0.24))
        self.assertEqual([f.frame_id for f in selected], [1, 2])
        self.assertEqual(read_reference(self.path, 0.081).timestamp_s, 0.20)
        self.assertEqual(list(iter_frames(self.path, 2.0)), [])
        with self.assertRaisesRegex(ValueError, "No video frame"):
            read_reference(self.path, 0.25)

    def test_lossless_video_preserves_size_and_rgb(self):
        path = self.path.with_suffix(".avi")
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 25, (32, 24))
        try:
            self.assertTrue(writer.isOpened())
            for i in range(4):
                writer.write(np.full((24, 32, 3), (80, 20, i * 49), dtype=np.uint8))
        finally:
            writer.release()
        frame = read_reference(path, 0.05)
        self.assertEqual((frame.frame_id, frame.timestamp_s), (2, 0.08))
        self.assertEqual((frame.image.size, frame.image.mode), ((32, 24), "RGB"))
        self.assertEqual(frame.image.getpixel((0, 0)), (98, 20, 80))

    def test_bad_parameters_and_missing_path(self):
        for kwargs in ({"start_s": -1}, {"start_s": float("nan")}, {"end_s": 0},
                       {"end_s": float("inf")}, {"every": 0}, {"every": 1.5}, {"every": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                list(iter_frames(self.path, **kwargs))
        with self.assertRaises(FileNotFoundError):
            read_reference(self.path.with_suffix(".mov"), 0)

    @patch("adapters.video.cv2.VideoCapture")
    def test_nonzero_origin_and_early_close(self, open_video):
        decoder = open_video.return_value
        decoder.grab.side_effect = [True, True, True, False]
        decoder.get.side_effect = [3200, 3240, 3310]
        decoder.retrieve.return_value = (True, np.zeros((12, 16, 3), dtype=np.uint8))
        frame = read_reference(self.path, 0.04)
        self.assertEqual((frame.frame_id, frame.timestamp_s), (1, 0.04))
        self.assertEqual(decoder.grab.call_count, 2)
        decoder.retrieve.assert_called_once()
        decoder.release.assert_called_once()

    def test_invalid_clock_releases_decoder(self):
        for pts_ms in (float("nan"), 1000, 999):
            with self.subTest(pts_ms=pts_ms), patch("adapters.video.cv2.VideoCapture") as open_video:
                decoder = open_video.return_value
                decoder.grab.side_effect = [True, True, False]
                decoder.get.side_effect = [1000, pts_ms]
                with self.assertRaisesRegex(ValueError, "(?i)timestamp"):
                    list(iter_frames(self.path, start_s=1))
                decoder.retrieve.assert_not_called()
                decoder.release.assert_called_once()
