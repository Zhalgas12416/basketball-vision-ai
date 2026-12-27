import json
import unittest
from collections import Counter

import numpy as np

from evaluation import confidence as study


class ConfidenceTests(unittest.TestCase):
    def test_precision_separates_officials_and_unmatched(self):
        truth = [
            {"role": "player", "box": [0, 0, 20, 40]},
            {"role": "referee", "box": [40, 0, 60, 40]},
        ]
        boxes = [{"box": r["box"]} for r in truth] + [{"box": [80, 0, 100, 40]}]
        counts = study.score(truth, [(True, False)] * 2, boxes)
        rates = study.metrics(counts)
        self.assertEqual(rates["player_precision"], 1 / 3)
        self.assertEqual(rates["labeled_person_precision"], 2 / 3)
        self.assertEqual(rates["recall"], 1)
        self.assertEqual(rates["unmatched"], 1)

    def test_proposal_features_exclude_self(self):
        json.dumps(study.flags([[0, 0, 20, 30]], 1))
        self.assertEqual(study.flags([[0, 0, 20, 30]], 1), [(True, False)])
        self.assertEqual(
            study.flags([[0, 0, 20, 80], [2, 0, 22, 80]], 1), [(False, True)] * 2
        )

    def test_fallback_and_float32_boundary(self):
        b = {"confidence": float(np.float32(0.01)), "small": True, "crowded": True}
        self.assertEqual(study.bin_key(b, [0.5, 0.01], ()), (0.01,))
        self.assertEqual(
            study.calibrated(
                b, [0.5, 0.01], {"global": {(0.01,): 0.23}, "both": {}}, "both"
            ),
            0.23,
        )

    def test_matched_counts_cannot_double(self):
        b = {"box": [0, 0, 30, 40], "confidence": 0.6, "small": True, "crowded": True}
        data = [
            ("game", [{"role": "player", "box": b["box"]}], [(True, False)], [b, b])
        ]
        counts = study.sweep(data, [0.5], study.fit(data, [0.5]))
        self.assertEqual(counts["raw", 0.5, "game"]["player_matches"], 1)
        self.assertEqual(counts["raw", 0.5, "game"]["unmatched"], 1)

    def test_bootstrap_paired_identity(self):
        c = Counter(player=4, player_matches=3, proposals=5)
        result = study.bootstrap({("raw", 0.5, "game"): c}, ("raw", 0.5))
        self.assertEqual(result["recall"], [0, 0])

    def test_development_and_calibration_only(self):
        self.assertEqual(study.SPLITS, ("development", "calibration"))
