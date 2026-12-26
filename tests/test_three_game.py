import unittest

from evaluation.three_game import partition


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"source": str(i), "split": s}
            for i, s in enumerate(("dev", "test", "validation", "dev"))
        ]
        self.rows.append(dict(self.rows[1]))

    def test_rotating_validation(self):
        plan, new = partition(self.rows)
        self.assertEqual(set(new), {2})
        self.assertEqual(new[2]["split"], "dev")
        self.assertEqual(self.rows[2]["split"], "validation")
        self.assertEqual(plan["test"], ["1"])
        self.assertEqual({f["validation"][0] for f in plan["folds"]}, {"0", "2", "3"})
        for fold in plan["folds"]:
            self.assertEqual(
                set(fold["train"]), {"0", "2", "3"} - set(fold["validation"])
            )

    def test_overlapping_recordings(self):
        self.rows[2]["source"] = "1"
        with self.assertRaises(ValueError):
            partition(self.rows)
