import unittest
import cv2
import numpy as np
from identification.foreground_features import extract, VARIANTS
from identification.uniform_features import extract as original, region_box


class ForegroundFeatures(unittest.TestCase):
    def test_colour_support_preserved(self):
        # Colour lies inside the old YCrCb skin box.
        rgb = np.full((180,120,3),[173,90,62],dtype=np.uint8)
        box = (10,10,110,170)
        self.assertIsNone(original(rgb,box,region="skin"))
        for variant in VARIANTS:
            f = extract(rgb,box,variant)
            self.assertEqual(f.shape,(3,))
            self.assertTrue(np.allclose(f, original(rgb,box,region="adaptive")))

    def test_core_discount(self):
        rgb = np.full((180,120,3),[220,20,20],dtype=np.uint8)
        box = (10,10,110,170)
        x,y,r,b = region_box(box,"adaptive")
        rgb[y:b,x+3*(r-x)//10:x+7*(r-x)//10]=[20,20,200]
        base = original(rgb,box,region="adaptive")
        feature = extract(rgb,box,"spatial_median")
        blue = original(np.full_like(rgb,[20,20,200]),box,region="adaptive")
        self.assertLess(np.linalg.norm(feature-blue),np.linalg.norm(base-blue))

    def test_tiny_or_invalid(self):
        rgb = np.zeros((60,60,3),dtype=np.uint8)
        self.assertIsNone(extract(rgb,(0,0,5,5)))
        with self.assertRaises(ValueError):
            extract(rgb,(1,1,10,10),"invalid")

    def test_mask_free_hue_wrap(self):
        blue = np.full((180,120,3),[20,20,200],dtype=np.uint8)
        red = np.full_like(blue,[200,20,20])
        box=(10,10,110,170)
        self.assertGreater(np.linalg.norm(extract(blue,box)-extract(red,box)),.5)
