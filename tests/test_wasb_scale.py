import unittest

import numpy as np

from evaluation.wasb_scale import OFFSETS, choose, crop_views, check_time


class ScaleTest(unittest.TestCase):
    def test_grid_rgb_and_crop_edge(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        for i, (x, y) in enumerate(OFFSETS):
            frame[y, x] = [5, 6, i]
        frame[1079, 1919] = 255
        views = crop_views(frame)
        self.assertEqual(views.shape, (9, 288, 512, 3))
        for i, view in enumerate(views):
            self.assertEqual(view[0, 0].tolist(), [i, 6, 5])
        self.assertEqual(OFFSETS[4], (480, 270))
        self.assertEqual(OFFSETS[-1], (960, 540))

    def test_tied_mass_then_stronger_component(self):
        hm = np.full((288, 512), .5, dtype=np.float32)
        self.assertEqual(choose(None, hm, 0), None)
        hm[8, 16] = .75
        first = choose(None, hm, 4)
        self.assertEqual(first[1], [510, 285])
        self.assertEqual(choose(first, hm, 5), first)
        hm[8, 17] = .75
        self.assertEqual(choose(first, hm, 8)[1], [990.9375, 555])

    def test_deadline(self):
        with self.assertRaises(TimeoutError):
            check_time(0, 120)
        check_time(0, 119)
