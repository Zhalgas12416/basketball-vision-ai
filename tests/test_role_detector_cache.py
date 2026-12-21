import unittest

from evaluation.role_detector_cache import match_detections


class DetectorRoleMatchingTests(unittest.TestCase):
    def test_match_uses_role_independent_one_to_one_assignment(self):
        truth = [
            {"role": "player", "box": [0, 0, 10, 10]},
            {"role": "referee", "box": [4, 0, 14, 10]},
        ]
        proposals = [
            {"box": [2, 0, 12, 10], "confidence": .95},
            {"box": [0, 0, 5, 10], "confidence": .7},
            {"box": [25, 0, 30, 10], "confidence": .6},
        ]

        matched = match_detections(truth, proposals)

        self.assertEqual([row["truth_index"] for row in matched], [1, 0, None])
        self.assertEqual([row["box"] for row in matched], [row["box"] for row in proposals])
        self.assertEqual([row["confidence"] for row in matched], [.95, .7, .6])
        self.assertAlmostEqual(matched[0]["iou"], 2 / 3)
        self.assertEqual(matched[1]["iou"], .5)
        self.assertIsNone(matched[2]["iou"])

    def test_frame_with_missing_or_unmatched_proposals(self):
        truth = [{"role": "player", "box": [0, 0, 10, 10]}]
        proposals = [{"box": [0, 0, 10, 10], "confidence": .7}]
        self.assertEqual(match_detections(truth, []), [])
        self.assertEqual(match_detections([], proposals),
                         [dict(proposals[0], truth_index=None, iou=None)])
