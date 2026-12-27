import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation import multigame as m


class MultiGameTests(unittest.TestCase):
    def test_default_and_unrecognized_config(self):
        cfg = m.read_json(Path("configs/multigame.json"))
        m.validate(cfg)
        with self.assertRaises(ValueError):
            m.validate(dict(cfg, extra=True))
        with self.assertRaises(ValueError):
            m.validate(dict(cfg, proposals="development.jsonl"))

    def test_game_leakage(self):
        groups = {"development": ["a"], "calibration": ["b"], "final": ["c"]}
        m.check_groups(groups)
        for games in ([], ["c", "c"], ["a"], ["b"]):
            with self.assertRaises(ValueError):
                m.check_groups(dict(groups, final=games))

    def test_detector_misses_are_not_rejections(self):
        scores = m.role_metrics(
            {
                "player": {"observed": 4, "guard_accepted": 3, "missed_by_detector": 2},
                "referee": {
                    "observed": 2,
                    "guard_accepted": 1,
                    "missed_by_detector": 12,
                },
            }
        )
        self.assertEqual(scores["player_recall"], 0.5)
        self.assertEqual(scores["matched_player_retention"], 0.75)
        self.assertEqual(scores["matched_referee_rejection"], 0.5)
        self.assertIsNone(m.role_metrics({})["matched_referee_rejection"])

    def test_team_abstentions(self):
        scores = m.team_metrics(
            {
                "matched_players": 7,
                "annotated_players": 10,
                "team_assigned": 5,
                "team_labeled": 10,
                "aligned_correct": 4,
                "fixed_correct": 1,
                "assigned_referees": 0,
                "matched_referees": 0,
            }
        )
        self.assertEqual(scores["aligned_precision"], 0.8)
        self.assertEqual(scores["aligned_recall"], 0.4)
        self.assertEqual(scores["fixed_recall"], 0.1)

    def test_per_game_drift_even_if_total_stays_constant(self):
        with TemporaryDirectory() as d:
            out = Path(d)
            (out / "team").mkdir()
            (out / "role").mkdir()
            m.save(out / "role/results.json", {"per_game": {}})

            def write(a, b):
                m.save(
                    out / "team/results.json",
                    {"results": {"detector_guard": {"per_game": {"a": a, "b": b}}}},
                )

            write(1, 2)
            with self.assertRaises(ValueError):
                m.check_regression(out, "")
            expected = m.read_json(out / "comparison.json")["observed"]
            m.check_regression(out, expected)
            write(2, 1)
            with self.assertRaises(ValueError):
                m.check_regression(out, expected)
