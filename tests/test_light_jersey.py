import unittest

import cv2
import numpy as np

from identification.light_jersey import read_light


def uniform(text, shorts=False):
    image = np.full((400, 180, 3), 215, np.uint8)
    scale = 1. if shorts else 1.7
    width = cv2.getTextSize(text, 0, scale, 5)[0][0]
    origin = ((180 - width) // 2, 255 if shorts else 105)
    cv2.putText(image, text, origin, 0, scale, (105, 160, 105), 5, cv2.LINE_AA)
    return cv2.GaussianBlur(image, (9, 9), 2)


class LightUniformTests(unittest.TestCase):
    def test_torso_single_and_pair(self):
        for text in ("4", "13", "23", "42"):
            number, score, gap = read_light(uniform(text))
            self.assertEqual(number, text)
            self.assertGreater(score, .84)
            self.assertGreater(gap, .06)

    def test_smaller_shorts_pair(self):
        self.assertEqual(read_light(uniform("10", shorts=True))[0], "10")
        self.assertIsNone(read_light(uniform("4", shorts=True))[0])

    def test_conflicting_print_abstains(self):
        combined = np.minimum(uniform("13"), uniform("23", shorts=True))
        self.assertIsNone(read_light(combined)[0])

    def test_ambiguous_or_out_of_scope(self):
        image = uniform("23")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        for invalid in (image[:60], image[:, :15], np.full_like(image, 215),
                        cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)):
            self.assertEqual(read_light(invalid), (None, 0., 0.))
        self.assertIsNone(read_light(image, margin=1.)[0])
