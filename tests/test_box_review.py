import json
import tempfile
import unittest
from pathlib import Path

from evaluation.box_queue import choose, iou
from evaluation.box_review import Decisions


class BoxReviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.queue = self.root / "queue.json"
        self.item = {
            "row": {"split": "dev", "source": "game", "source_pts": 10},
            "box": [10, 20, 30, 40],
        }
        self.queue.write_text(json.dumps([self.item]))

    def test_review_is_explicit(self):
        d = Decisions(self.root)
        self.assertEqual(d.pending(), 0)
        self.assertFalse(d.path.exists())
        d.decide(0, "accepted", [11, 21, 31, 41])
        self.assertIsNone(Decisions(self.root).pending())
        self.assertEqual(json.loads(self.queue.read_text()), [self.item])
        d.decide(0, "uncertain", self.item["box"])
        self.assertIsNone(d.doc["reviews"]["0"]["xyxy"])
        d.undo()
        self.assertEqual(d.doc["reviews"]["0"]["xyxy"], [11, 21, 31, 41])
        d.undo()
        self.assertEqual(Decisions(self.root).pending(), 0)

    def test_invalid_and_changed(self):
        d = Decisions(self.root)
        for box in [[0, 0, 0, 1], [-1, 1, 2, 3], [10, 20, 2000, 40]]:
            with self.assertRaises(ValueError):
                d.decide(0, "accepted", box)
        d.decide(0, "rejected", None)
        self.queue.write_text(json.dumps([self.item, self.item]))
        with self.assertRaises(ValueError):
            Decisions(self.root)
        self.item["row"]["split"] = "test"
        self.queue.write_text(json.dumps([self.item]))
        with self.assertRaisesRegex(ValueError, "development"):
            Decisions(self.root)

    def test_proposal_and_overlap(self):
        self.assertEqual(choose({"u": 1, "v": 1}, {}), ("manual", [0, 0, 19, 19]))
        self.assertAlmostEqual(iou([0, 0, 2, 2], [1, 0, 3, 2]), 1 / 3)
        self.assertEqual(iou(None, [0, 0, 2, 2]), 0)

    def test_keyboard_bounds(self):
        from evaluation.box_sizing import nudge, resize

        box = [0, 0, 20, 20]
        self.assertEqual(nudge(box, -1, -1), box)
        self.assertEqual(nudge(box, 1, 1), [1, 1, 21, 21])
        self.assertEqual(resize(box, 1.1), [0, 0, 22, 22])
        self.assertEqual(resize(box, 0.9), [1, 1, 19, 19])
        self.assertEqual(
            resize([1919, 1079, 1920, 1080], 0.9), [1919, 1079, 1920, 1080]
        )

    def test_proposal_optional_and_progress(self):
        self.item["row"]["diameter"] = "52"
        self.queue.write_text(json.dumps([self.item]))
        d = Decisions(self.root)
        self.assertNotEqual(d.suggestions[0], self.item["box"])
        self.assertFalse(d.doc["reviews"])
        d.decide(0, "accepted", d.suggestions[0])
        self.assertIn("1/1 edited", d.progress())
        d.undo()
        self.assertIn("New reviews 0", d.progress())
