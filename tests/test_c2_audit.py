import tempfile
import unittest
from pathlib import Path

from evaluation.c2_audit import interval, review, save


class AuditTests(unittest.TestCase):
    def test_zero_is_not_proof_of_absence(self):
        lo, hi = interval(0, 240)
        self.assertAlmostEqual(lo, 0)
        self.assertGreater(hi, 0.01)

    def test_mixed_review(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            save(
                out / "key.json",
                [{"source": "miss"}, {"source": "extra", "iou": 0.5}]
                + [{"source": "extra", "iou": 0.0}] * 239,
            )
            a, b = out / "first.txt", out / "second.txt"
            a.write_text("P" + "S" * 240)
            b.write_text("P" + "S" + "B" * 2 + "S" * 237)
            result = review(out, a, b, {"2": "L"})
            self.assertEqual(result["agreement"], 238)
            self.assertEqual(result["labels"]["D"]["n"], 1)
            self.assertEqual(result["labels"]["L"]["n"], 1)
            self.assertEqual(result["labels"]["U"]["n"], 1)
            self.assertEqual(result["labels"]["S"]["n"], 237)
            b.write_text("S")
            with self.assertRaises(ValueError):
                review(out, a, b, {})
