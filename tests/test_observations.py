import json
import unittest
from dataclasses import asdict, replace

import numpy as np

from adapters.base_tracker import Observation, decode_mask, encode_mask


class ObservationTests(unittest.TestCase):
    def test_column_major_runs_and_json_round_trip(self):
        mask = np.array([[1, 0, 1], [0, 0, 1]], dtype=np.uint8)
        rle = encode_mask(mask)
        self.assertEqual(rle, {"size": [2, 3], "counts": [0, 1, 3, 2], "order": "F"})
        row = Observation("clip", 7, 0.11, "player", (0, 0, 3, 2), "sam", 0.95, "04", rle)
        restored = Observation(**json.loads(json.dumps(asdict(row))))
        self.assertEqual(row, restored)
        np.testing.assert_array_equal(decode_mask(restored.mask_rle), mask)

    def test_constant_and_random_masks(self):
        rng = np.random.default_rng(27)
        for mask in (np.zeros((3, 1)), np.ones((1, 6)), rng.random((35, 79)) > 0.8):
            result = decode_mask(encode_mask(mask))
            self.assertEqual(result.dtype, np.bool_)
            np.testing.assert_array_equal(result, mask)

    def test_invalid_masks(self):
        for mask in ([True], [[2]], np.empty((2, 0))):
            with self.assertRaises(ValueError):
                encode_mask(mask)
        rle = encode_mask(np.ones((2, 3)))
        for changes in ({"order": "C"}, {"size": [6]}, {"counts": [4]},
                        {"counts": [-1, 7]}, {"counts": [2.5, 3.5]}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                decode_mask({**rle, **changes})

    def test_invalid_observations(self):
        row = Observation("clip", 0, 0.0, "player", (0, 0, 2, 3), "sam")
        for changes in (
            {"clip_id": ""}, {"frame_id": -1}, {"timestamp_s": np.nan},
            {"label": "unknown"}, {"source": "unknown"}, {"confidence": 1.1},
            {"bbox_xyxy": None}, {"bbox_xyxy": (1, 0, 1, 2)}, {"bbox_xyxy": (0, 0, 2, np.inf)},
            {"source": "fallback"}, {"source": "missing", "label": "basketball"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(row, **changes)
