"""Small textured players moving against a stationary background."""

import unittest

import cv2
import numpy as np
from PIL import Image

from adapters.flow_tracker import track_flow
from adapters.video import VideoFrame


SEEDS = {"one": [20, 30, 52, 94]}
JERSEY = np.random.default_rng(21).integers(0, 256, (64, 32), dtype=np.uint8)


def frame(i, x=20, y=30, visible=True):
    gray = np.zeros((140, 160), np.uint8)
    gray[110:120, ::3] = 255  # Repeated high-contrast marks on the floor.
    if visible:
        gray[y:y+64, x:x+32] = JERSEY
    return VideoFrame(2 * i, i / 30, Image.fromarray(gray).convert("RGB"))


class FlowTests(unittest.TestCase):
    def test_motion_across_multiple_frames(self):
        inputs = [frame(i, 20 + 3*i, 30 + i) for i in range(10)]
        results = list(track_flow(inputs, "clip", SEEDS))
        self.assertEqual(len(results), len(inputs))
        for i, (f, (row,)) in enumerate(results):
            self.assertIs(f, inputs[i])
            self.assertEqual((row.frame_id, row.timestamp_s), (2*i, i/30))
            self.assertEqual(row.temp_track_id, "one")
            self.assertEqual(row.source, "flow" if i else "manual")
            np.testing.assert_allclose(row.bbox_xyxy, [20+3*i, 30+i, 52+3*i, 94+i], atol=.15)
            if i:
                self.assertTrue(0 < row.confidence <= 1)

    def test_occlusion_does_not_reassign_id(self):
        inputs = [frame(0), frame(1), frame(2, visible=False), frame(3)]
        rows = [rows for _, rows in track_flow(inputs, "clip", SEEDS)]
        self.assertEqual([len(r) for r in rows], [1, 1, 0, 0])

    def test_player_approaching_camera(self):
        original = cv2.GaussianBlur(np.array(frame(0).image), (5, 5), 1)
        inputs = []
        for i in range(9):
            zoom = cv2.getRotationMatrix2D((36, 62), 0, 1 + .02 * i)
            image = Image.fromarray(cv2.warpAffine(original, zoom, (160, 140)))
            inputs.append(VideoFrame(i, i / 60, image))
        _, (last,) = list(track_flow(inputs, "clip", SEEDS))[-1]
        x, y, r, b = last.bbox_xyxy
        np.testing.assert_allclose([(x+r)/2, (y+b)/2], [36, 62], atol=2)
        self.assertTrue(1.05 < (b-y) / 64 < 1.25)

    def test_invalid_seeds(self):
        for seed in ({"one": [1, 4, 2, 15]}, {"one": [0, 0, 170, 100]},
                     {"one": [4, 4, np.nan, 120]}, {"": SEEDS["one"]}, []):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                next(track_flow([frame(0)], "clip", seed))
        with self.assertRaisesRegex(ValueError, "textured"):
            next(track_flow([frame(0, visible=False)], "clip", SEEDS))

    def test_empty_seeds_and_changed_size(self):
        inputs = [frame(0), VideoFrame(1, 0.04, Image.new("RGB", (200, 150)))]
        iterator = track_flow(inputs, "clip", {})
        self.assertEqual(next(iterator)[1], [])
        with self.assertRaisesRegex(ValueError, "size"):
            next(iterator)
