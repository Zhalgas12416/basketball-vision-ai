from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluation.verify_video_run import check_autonomous_export


class CheckAutonomousExportTests(unittest.TestCase):
    def test_legacy_automatic_label_does_not_override_assisted_evidence(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            status = dict(input_mode="automatic", reviewed_events=0)
            shot = dict(event_id="E1", input_mode="automatic", evidence=[dict(kind="near_rim")])
            check_autonomous_export(root, status, [shot])

            with self.assertRaisesRegex(ValueError, "without scoreboard"):
                check_autonomous_export(root, dict(status, scoreboard={"readings": 0}), [shot])
            for kind in ("scoreboard_increase", "reviewed_native_frame", "matching_annotated_outcome"):
                with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "E1"):
                    check_autonomous_export(root, status, [dict(shot, evidence=[dict(kind=kind)])])
            with self.assertRaisesRegex(ValueError, "E1"):
                check_autonomous_export(root, status, [dict(shot, input_mode="oracle")])
            with self.assertRaisesRegex(ValueError, "zero reviewed"):
                check_autonomous_export(root, dict(status, reviewed_events=1), [shot])

            (root/"scoreboard.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "without scoreboard"):
                check_autonomous_export(root, status, [shot])
