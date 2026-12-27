import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageFilter

from identification.jersey_quality import assess
from identification.jersey_variants import variant
from scripts.measure_jersey_quality import predict
from scripts.score_jersey_quality import classification, cut, overlap, rank


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.blank = Image.new("RGB", (96, 80), "white")
        stripes = (np.indices((80, 96))[1]//4 % 2 * 255).astype("uint8")
        self.sharp = Image.fromarray(stripes).convert("RGB")

    def test_reject_uniform_and_blurred(self):
        self.assertEqual(assess(self.blank)[1], "low_detail")
        self.assertEqual(assess(self.sharp)[1], "accepted")
        self.assertEqual(assess(self.sharp.filter(ImageFilter.GaussianBlur(6)))[1], "low_detail")

    def test_rejection_precedes_reader_and_bypass_preserves_keys(self):
        crops = {1: (self.blank, 240, []), 2: (self.sharp, 240, [])}
        reader = lambda images: ["00"] * len(images)
        self.assertEqual(predict(crops, "filtered", "vlm", reader), ({1: None, 2: "00"}, 1, 1))
        self.assertEqual(predict(crops, "native", "vlm", reader), ({1: "00", 2: "00"}, 2, 2))
        result = predict({1: crops[1]}, "filtered", "vlm", self.fail)
        self.assertEqual(result, ({1: None}, 0, 0))

    def test_no_mutation_and_dimensions(self):
        source = self.sharp.tobytes()
        for kind in ("masked", "adaptive", "sharpen", "clahe", "upscale"):
            patch = variant(self.sharp, kind)
            self.assertEqual(patch.mode, "RGB")
            self.assertEqual(patch.height, 160 if kind == "upscale" else 80)
        self.assertEqual(source, self.sharp.tobytes())

    def test_split_and_empty_selection(self):
        self.assertEqual(cut({1: 4, 2: 7, 3: 99}, {1, 2}, {2}), (1., 7))
        result = classification(set(), {2})
        self.assertIsNone(result["precision"])
        self.assertEqual(result["false_reject"], 1)

    def test_temporal_ranking_and_occlusion(self):
        rows = [SimpleNamespace(frame_id=i, temp_track_id="a", bbox_xyxy=(0, 0, 20, 100))
                for i in range(4)]
        values = {(i, "a"): x for i, x in enumerate([3, 2, 3, 4])}
        self.assertEqual(rank({1: rows}, values, values, 2), {(0, "a"), (3, "a")})
        self.assertEqual(overlap(rows[0], rows), 0.)
        other = SimpleNamespace(temp_track_id="b", bbox_xyxy=(10, 0, 30, 100))
        self.assertAlmostEqual(overlap(rows[0], [other]), .5)
