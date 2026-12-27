import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.role_offcourt_replay import replay
from evaluation.team_cache import digest
from scripts.team_run import dump


class OffcourtReplayTest(unittest.TestCase):
    def test_rejects_a_regression_game_used_for_fitting(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for split, game in (("validation", "known"), ("test", "new")):
                manifest = root / f"{split}_frames.csv"
                manifest.write_text(
                    "clip_id,frame_id,timestamp_s,image,calibration\n"
                    f"{game},0,0,frame.png,1\n",
                    encoding="utf8",
                )
            policy = root / "policy.json"
            detector = root / "detector.json"
            frozen = root / "frozen.json"
            dump(policy, {"policy": {}})
            dump(detector, {"policy": {}, "detector_referee_guard": {}})
            dump(frozen, {"winner": {"cutoff": .1}, "fitting_policy_sha256": digest(policy),
                          "development_games": ["known"]})
            with self.assertRaisesRegex(ValueError, "games must be disjoint"):
                replay(root, root / "cache", policy, detector, frozen, root / "out")
