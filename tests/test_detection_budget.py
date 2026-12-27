import unittest
from collections import Counter

import numpy as np

from evaluation import detection_budget as budget


class BudgetTests(unittest.TestCase):
    def test_oracle_can_reassign_but_not_share_a_box(self):
        self.assertEqual(budget.maximum([[0, 1], [0], [1], []]), 2)
        self.assertEqual(budget.maximum([[0], [0]]), 1)
        self.assertEqual(budget.maximum([]), 0)

    def test_exclusive_gates(self):
        def cause(overlap, person=True, obj=1, score=1, post=0):
            return budget.attribute(
                np.array([overlap]),
                np.array([person]),
                np.array([obj]),
                np.array([score]),
                post,
                0.5,
            )

        self.assertEqual(cause(0.29), "no_near_box")
        self.assertEqual(cause(0.3), "localization")
        self.assertEqual(cause(0.5, False), "class")
        self.assertEqual(cause(0.5, True, 0.49, 0.4), "objectness")
        self.assertEqual(cause(0.5, True, 0.9, 0.49), "joint_confidence")
        self.assertEqual(cause(0.5, True, 0.7, 0.5), "nms")
        self.assertEqual(cause(0.5, post=0.5), "assignment_competition")

    def test_person_oracle_and_duplicate_match(self):
        raw = np.zeros((1, 8400, 85), dtype=np.float32)
        raw[0, 0, :6] = [0.5, 0.5, 0, 0, 0.9, 0.9]
        target = {"role": "player", "box": [0, 0, 8, 8]}
        record = {
            "size": [640, 640],
            "game": "fixture",
            "frame": 0,
            "truth": [target, target],
            "detections": [{"box": target["box"], "truth_index": 0}],
        }
        oracle = {str(t): Counter() for t in (0.3, 0.5, 0.75)}
        result = list(budget.diagnose(record, raw, oracle))
        self.assertEqual(oracle["0.5"]["pre_nms"], 1)
        self.assertEqual(result[1]["cause"], "assignment_competition")
        self.assertEqual(budget.summarize(result)["missed"], 1)

    def test_calibration_excluded_in_numeric_order(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as folder:
            file = Path(folder) / "observations"
            file.write_text(
                "\n".join(
                    json.dumps({"game": g, "frame": i})
                    for i in (12, 2, 5)
                    for g in "ab"
                )
            )
            self.assertEqual([x["frame"] for x in budget.scored_frames(file)], [12, 12])
