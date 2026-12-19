import unittest

import cv2
import numpy as np

from identification.recovery_jersey import build_reader


class RecoveryJerseyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.read = staticmethod(build_reader())

    def test_synthetic_digit_set_and_double_digits(self):
        for label in [str(i) for i in range(10)] + ["12", "44"]:
            with self.subTest(label=label):
                crop = np.full((300, 120, 3), 24, np.uint8)
                cv2.putText(crop, label, (40, 83), 0, 1.2, (245, 245, 245), 3, cv2.LINE_AA)
                result = self.read(cv2.GaussianBlur(crop, (11, 11), 1.5))
                self.assertEqual(result["number"], label)
                self.assertGreater(result["confidence"], .86)

    def test_no_readable_glyph(self):
        for crop in [np.zeros((300, 120, 3), np.uint8),
                     np.full((300, 120, 3), 220, np.uint8),
                     np.zeros((30, 12, 3), np.uint8)]:
            self.assertIsNone(self.read(crop)["number"])

    def test_occluded_neighbor_vetoes_single_digit(self):
        crop = np.full((300, 120, 3), 24, np.uint8)
        cv2.putText(crop, "8", (40, 83), 0, 1.2, (245, 245, 245), 3, cv2.LINE_AA)
        crop[0:150, 67:] = 220
        self.assertIsNone(self.read(crop)["number"])
