import unittest

import numpy as np

from identification.uniform_features import REGIONS, SPACES, extract, region_box, swatch


class UniformFeaturesTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((200, 160, 3), [30, 60, 160], np.uint8)
        self.box = (20, 0, 140, 200)

    def test_shapes_and_scales(self):
        mask = np.ones(self.rgb.shape[:2], bool)
        for region in REGIONS:
            for space in SPACES:
                with self.subTest(region=region, space=space):
                    v = extract(self.rgb, self.box, region=region, space=space, mask=mask)
                    size = {"histogram": 16, "spatial": 32}.get(space, 3)
                    self.assertEqual(v.shape, (size * (2 if region == "multi" else 1),))
                    self.assertTrue(np.isfinite(v).all())
                    if size > 3:
                        self.assertAlmostEqual(v.sum(), 1)
        self.assertTrue(mask.all())
        self.assertEqual(swatch(self.rgb, self.box), (30, 60, 160))
        self.assertTrue(all(type(k) is int for k in swatch(self.rgb, self.box)))

    def test_circular_hue_and_neutral_intensity(self):
        def feature(color, space="hsv"):
            return extract(np.full_like(self.rgb, color), self.box, space=space)
        left, right = feature([255, 0, 9]), feature([255, 9, 0])
        self.assertLess(np.linalg.norm(left-right), .1)
        np.testing.assert_allclose(feature(255), [0, 0, 1])
        np.testing.assert_allclose(feature(0), [0, 0, 0])
        np.testing.assert_allclose(feature(0, "normalized"), np.full(3, 1/3))
        self.assertNotEqual(feature(255, "histogram").argmax(), feature(0, "histogram").argmax())
        np.testing.assert_allclose(feature([80, 120, 40], "normalized"),
                                   feature([40, 60, 20], "normalized"))

    def test_mask_requires_correspondence_and_enough_pixels(self):
        mask = np.zeros(self.rgb.shape[:2], bool)
        self.assertIsNone(extract(self.rgb, self.box, region="masked"))
        self.assertIsNone(extract(self.rgb, self.box, region="masked", mask=mask))
        mask[:, :76] = True
        self.rgb[:, 76:] = [255, 255, 255]
        np.testing.assert_allclose(extract(self.rgb, self.box, region="masked",
                                           mask=mask, space="rgb")*255, [30, 60, 160])
        with self.assertRaises(ValueError):
            extract(self.rgb, self.box, mask=mask[1:])

    def test_geometry_and_multiregion(self):
        self.assertEqual(region_box(self.box, "adaptive"), (62, 40, 98, 92))
        self.assertIsNone(extract(self.rgb, (-40, 0, 40, 200)))
        self.assertIsNone(extract(self.rgb, (20, 20, 22, 24)))
        self.rgb[100:] = [255, 0, 0]
        pair = extract(self.rgb, self.box, region="multi", space="rgb")
        np.testing.assert_allclose(pair * np.sqrt(2)*255, [30, 60, 160, 255, 0, 0])
        with self.assertRaises(ValueError):
            extract(self.rgb, self.box, space="typo")

    def test_background_proxy_uses_central_seed(self):
        self.rgb[:, 66:94] = [10, 150, 40]
        v = extract(self.rgb, self.box, region="foreground", space="rgb")
        np.testing.assert_allclose(v*255, [10, 150, 40])
