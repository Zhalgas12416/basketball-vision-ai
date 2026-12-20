import unittest

from configs.team_classification import CANDIDATE
from identification.team_prototypes import classify
from identification.team_stress import scene


class TeamGeneralization(unittest.TestCase):
    def test_reference_independence(self):
        rows = list(scene("clean"))
        result = classify(rows, **CANDIDATE)
        blind = classify([dict(r, truth=None, subject=None) for r in rows], **CANDIDATE)
        self.assertEqual([r["truth"] for r in rows], [r["team"] for r in blind])
        self.assertEqual([r["p_a"] for r in result], [r["p_a"] for r in blind])

    def test_separation_guard(self):
        for case in ("similar", "clean"):
            rows = list(scene(case))
            if case == "clean":
                rows = [r for r in rows if r["truth"] == "A"]
            self.assertTrue(all(r["team"] == "UNKNOWN" for r in classify(rows, **CANDIDATE)))

    def test_recovery(self):
        for case in ("wrong_start", "id_change", "occlusion"):
            rows = classify(list(scene(case)), **CANDIDATE)
            self.assertTrue(all(r["team"] == r["truth"] for r in rows[-16:]), case)

    def test_active_gate_precedence(self):
        rows = list(scene("clean"))
        rows[-1]["active"] = False
        self.assertEqual(classify(rows, **CANDIDATE)[-1]["team"], "NONPLAYER")
        self.assertEqual(classify(rows, **dict(CANDIDATE, gate=False))[-1]["team"], "B")

    def test_no_future_calibration(self):
        rows = list(scene("clean"))
        for row in rows:
            row["calibration"] = False
        self.assertTrue(all(r["team"] == "UNKNOWN" for r in classify(rows, **CANDIDATE)))
