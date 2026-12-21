from collections import Counter
import unittest

import numpy as np

from evaluation.role_detector_replay import (
    Boxes, evaluate_score, fit_forest, forest_score, serialize_forest, summarize,
)


class DetectorReplayTest(unittest.TestCase):
    def test_denominators_include_misses_and_unmatched_proposals_stay_unknown(self):
        boxes = Boxes(
            features=np.zeros((5, 35)), texture=np.zeros((5, 0)), confidence=np.ones(5),
            role=np.array(["player", "referee", "unmatched", "player", "referee"]),
            game=np.array(["a", "a", "a", "b", "b"]),
            keys=list(range(5)),
            truth={"a": Counter(player=2, referee=1), "b": Counter(player=1, referee=2)},
            frames=2,
        )
        base = np.array([True, True, True, True, False])
        candidate = np.array([True, False, False, False, False])
        result = summarize(boxes, {"baseline": base, "candidate": candidate}, base)
        self.assertEqual(result["total"]["player"]["annotated"], 3)
        self.assertEqual(result["total"]["player"]["missed_by_detector"], 1)
        self.assertEqual(result["total"]["referee"]["missed_by_detector"], 1)
        self.assertEqual(result["total"]["referee"]["lost_vs_reference"]["candidate"], 1)
        self.assertEqual(result["total"]["unmatched"]["proposals"], 1)
        self.assertEqual(result["per_game"]["a"]["player"]["lost_vs_reference"]["candidate"], 0)
        self.assertEqual(result["per_game"]["b"]["player"]["lost_vs_reference"]["candidate"], 1)


    def test_frozen_forest_replays_identical_scores(self):
        x = np.repeat([[0.] * 35, [1.] * 35], 30, axis=0)
        y = np.repeat([False, True], 30)
        model = fit_forest(x, y, 3)
        boxes = Boxes(x, np.empty((60, 0)), np.ones(60), np.array([]), np.array([]), [], {}, 1)
        spec = {"features": "combined", "forest": serialize_forest(model)}
        score = evaluate_score(boxes, spec)
        np.testing.assert_array_equal(score, forest_score(model, x))
        np.testing.assert_array_equal(score >= .5, y)
