"""Offline fixtures for the paired benchmark."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from scripts.benchmark_jerseys import fallback, parse, score, switches
from identification.jersey_ocr import vote


class BenchmarkTests(unittest.TestCase):
    def test_fallback_preserves_templates_and_checks_kit(self):
        a = (None, None, [("11", 1, None)])
        b = (None, None, [("4", 2, None)])
        self.assertEqual(fallback({1: "11", 2: None, 3: None},
                                  {1: "4", 2: "11", 3: "11"}, {1: a, 2: b, 3: a}),
                         {1: "11", 2: None, 3: "11"})

    def test_scoring_counts_abstentions_and_propagated_mistakes(self):
        group = [SimpleNamespace(frame_id=i, temp_track_id="p") for i in range(3)]
        labels = {(i, "p"): ("B", "00") for i in range(3)}
        pred = {(0, "p"): "0", (1, "p"): None, (2, "p"): "0"}
        result = score({1: group}, {1: "B"}, pred, labels)
        self.assertEqual(result["coverage"], 2/3)
        self.assertEqual(result["wrong"], 2)
        self.assertEqual(result["votes"][2]["wrong"], 3)
        self.assertEqual(result["votes"][3]["assigned"], 0)
        self.assertEqual(vote({1: "0", 2: "0"}), "0")

    def test_switches_include_suffixes_and_fallbacks_but_separate_teams(self):
        labels = {(5, "x"): ("B", "4"), (1, "p"): ("B", "4"),
                  (2, "q"): ("A", "4"), (8, "x"): ("B", "4")}
        self.assertEqual(switches(labels, {}), 1)
        ids = {(1, "p"): "B#4", (5, "x"): "B#4"}
        self.assertEqual(switches(labels, ids), 1)
        ids[8, "x"] = "B#4-2"
        self.assertEqual(switches(labels, ids), 1)
        ids[8, "x"] = "B#4"
        self.assertEqual(switches(labels, ids), 0)

    def test_label_keys_and_predictions(self):
        keys = {(1, "x"), (1, "y")}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "labels.csv"
            header = "frame_id,temp_track_id,team,number\n"
            path.write_text(header + "1,x,A,00\n")
            self.assertEqual(parse(path, keys, truth=True), {(1, "x"): ("A", "00")})
            with self.assertRaises(ValueError):
                parse(path, keys)
            for bad in ("1,x,A,1", "1,y,A,00", "1,z,A,1", "1,y,A,?", "1,y,,4"):
                path.write_text(header + "1,x,A,00\n" + bad)
                with self.assertRaises(ValueError):
                    parse(path, keys, truth=True)
