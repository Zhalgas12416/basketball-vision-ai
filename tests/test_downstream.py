import unittest

from evaluation.downstream import measured


class ImpactTests(unittest.TestCase):
    def test_sparse_labels_and_unobserved_frames(self):
        seq = [
            {"frame_id": i, "u": u, "v": 0}
            for i, u in enumerate([None, None, 16, 17, None])
        ]
        labels = {i: {"u": "0", "v": "0"} for i in (0, 2, 3)}
        result = measured(seq, labels)
        self.assertEqual(result["points"], 3)
        self.assertEqual(result["hits"], 1)
        self.assertEqual(result["misplaced"], 1)
        self.assertEqual(result["max_gap_frames"], 2)

    def test_missing_detection_has_undefined_conditional_precision(self):
        result = measured(
            [{"frame_id": 1, "raw_u": None, "raw_v": None}],
            {1: {"u": "4", "v": "4"}},
            True,
        )
        self.assertIsNone(result["localized_given_present"])
        self.assertEqual(result["hit_fraction"], 0)
