import unittest

import numpy as np
from PIL import Image, ImageChops, ImageColor

from visualization.debug_overlay import BALL, COURT, OBSERVED, PAPER, PLAYER, render_overlay


class OverlayTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("L", (480, 360), 42)
        self.size = (20, 10)
        # Deliberately point +Y *down* in this camera so the map must flip it.
        self.H = np.array([[20, 0, 40], [0, 20, 80], [0, 0, 1]])

    def test_marks_projection_and_measurement_at_original_pixels(self):
        result = render_overlay(self.image, self.H, self.size,
                                landmarks=[("A", (3, 2), (110, 130))])
        self.assertEqual(result.mode, "RGB")
        self.assertGreater(result.width, self.image.width)
        self.assertEqual(self.image.getpixel((100, 120)), 42)
        self.assertEqual(result.getpixel((100, 120)), ImageColor.getrgb(PAPER))
        self.assertEqual(result.getpixel((110, 130)), ImageColor.getrgb(OBSERVED))
        self.assertEqual(result.getpixel((240, 160)), ImageColor.getrgb(COURT))

    def test_ball_only_changes_the_source_view(self):
        baseline = render_overlay(self.image, self.H, self.size)
        result = render_overlay(self.image, self.H, self.size, ball=(110, 110))
        self.assertEqual(result.getpixel((110, 110)), ImageColor.getrgb(BALL))
        difference = ImageChops.difference(baseline, result)
        self.assertLessEqual(difference.getbbox()[2], self.image.width)

    def test_partial_calibration_outlines_only_the_lane(self):
        H = [[120, 0, 60], [0, -120, 300], [0, 0, 1]]
        result = render_overlay(self.image, H, (3, 2), units="lane units", region=[1, 0, 2, 1])
        cyan = ImageColor.getrgb(COURT)
        self.assertEqual(result.getpixel((180, 240)), cyan)       # lane boundary
        self.assertEqual(result.getpixel((60, 240)), (42,) * 3)  # no outer boundary
        self.assertEqual(result.getpixel((240, 240)), (42,) * 3)  # no halfway line

        # The inset's only solid cyan rectangle is the lane, open inside.
        panel = np.asarray(result)[:, self.image.width:]
        outline = np.all(panel == cyan, axis=2)
        rows = np.flatnonzero(outline.sum(axis=1) > 0.2 * panel.shape[1])
        self.assertEqual(len(rows), 2)
        self.assertFalse(outline[int(rows.mean()), panel.shape[1] // 2])

    def test_player_contact_maps_to_correct_court_quadrant(self):
        baseline = render_overlay(self.image, self.H, self.size)
        result = render_overlay(self.image, self.H, self.size, players=[("7", (140, 240))])
        self.assertEqual(result.getpixel((140, 240)), ImageColor.getrgb(PLAYER))
        diff = ImageChops.difference(baseline, result)
        panel = diff.crop((self.image.width, 0, result.width, result.height))
        # Inverting the camera gives (5, 8), the upper left of the floor plan.
        self.assertLess(panel.getbbox()[2], panel.width / 2)
        self.assertLess(panel.getbbox()[3], panel.height / 3)

    def test_rejects_invalid_court_or_pixel_data(self):
        for size in ((0, 10), (20, -1), (np.inf, 10)):
            with self.assertRaises(ValueError):
                render_overlay(self.image, self.H, size)
        with self.assertRaises(ValueError):
            render_overlay(self.image, self.H, self.size, ball=(np.nan, 10))
        with self.assertRaises(ValueError):
            render_overlay(self.image, self.H, self.size, region=(2, 0, 1, 1))
