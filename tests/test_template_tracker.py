import unittest

import numpy as np
from PIL import Image

from adapters.template_tracker import track_players
from adapters.video import VideoFrame


PATCH = np.random.default_rng(1).integers(0, 256, (6, 8), dtype=np.uint8)


def frame(index, *locations):
    pixels = np.zeros((30, 40), dtype=np.uint8)
    for x, y in locations:
        pixels[y:y + 6, x:x + 8] = PATCH
    return VideoFrame(index, index / 60, Image.fromarray(pixels).convert("RGB"))


class TemplateTests(unittest.TestCase):
    def test_translation_clips_at_image_edges_and_preserves_timing(self):
        frames = [frame(420, (29, 20)), frame(423, (32, 24)), frame(426, (32, 24))]
        seeds = {"A": (29.1, 20, 36.9, 26)}
        matches = track_players(frames, "test", seeds, search_radius=4)
        first, (manual,) = next(matches)
        self.assertIs(first, frames[0])
        self.assertEqual(manual.source, "manual")
        self.assertIsNone(manual.confidence)
        self.assertEqual(manual.bbox_xyxy, (29, 20, 37, 26))
        for original in frames[1:]:
            current, (row,) = next(matches)
            self.assertIs(current, original)
            self.assertEqual(row.frame_id, original.frame_id)
            self.assertEqual(row.timestamp_s, original.timestamp_s)
            self.assertEqual(row.source, "template")
            self.assertEqual(row.temp_track_id, "A")
            self.assertEqual(row.bbox_xyxy, (32, 24, 40, 30))
            self.assertAlmostEqual(row.confidence, 1.0, places=5)

    def test_lost_id_stays_lost_and_other_player_continues(self):
        both = ((0, 0), (25, 20))
        frames = [frame(0, *both), frame(1, (25, 20)), frame(2, *both), frame(3)]
        seeds = {"A": (0, 0, 8, 6), "B": (25, 20, 33, 26)}
        results = track_players(frames, "test", seeds, search_radius=4)
        ids = [[row.temp_track_id for row in rows] for _, rows in results]
        self.assertEqual(ids, [["A", "B"], ["B"], ["B"], []])

    def test_equal_candidates_prefer_previous_position(self):
        frames = [frame(0, (18, 5)), frame(1, (2, 5), (18, 5))]
        results = list(track_players(frames, "test", {"A": (18, 5, 26, 11)}))
        self.assertEqual(results[1][1][0].bbox_xyxy, (18, 5, 26, 11))

    def test_threshold_rejects_a_weak_match(self):
        frames = [frame(0, (0, 0)), frame(1, (0, 0))]
        frames[1].image.paste("black", (0, 0, 2, 6))
        for threshold, expected in [(0.1, 1), (0.99, 0)]:
            results = track_players(frames, "test", {"A": (0, 0, 8, 6)},
                                    min_score=threshold, search_radius=0)
            self.assertEqual(len(list(results)[1][1]), expected)

    def test_rejects_malformed_outside_or_flat_seeds(self):
        for box in [(-1, 1, 4, 5), (4, 0, 3, 7), (0, 0, 41, 5), (0, 0, 2),
                    (0, 0, float("nan"), 6), (10, 10, 18, 16)]:
            with self.subTest(box=box), self.assertRaises(ValueError):
                next(track_players([frame(0, (0, 0))], "test", {"A": box}))

    def test_no_seeds_streams_empty_results(self):
        frames = iter([frame(0), frame(1)])
        self.assertEqual(next(track_players(frames, "test", {}))[1], [])
        self.assertEqual(next(frames).frame_id, 1)
