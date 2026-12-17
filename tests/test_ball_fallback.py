import unittest
from dataclasses import replace
from unittest.mock import Mock

from adapters.ball_detector import merge_ball
from adapters.base_tracker import Observation


class BallFallbackTests(unittest.TestCase):
    frame = ("clip", 141, 4.7)
    ball = Observation(*frame, "basketball", (312, 178, 328, 194), "sam", 0.75)
    player = Observation(*frame, "player", (10, 20, 100, 200), "sam", temp_track_id="04")

    def test_primary_duplicates_and_non_ball_rows(self):
        detect = Mock()
        weaker = replace(self.ball, confidence=0.4)
        tied = replace(self.ball, bbox_xyxy=(500, 200, 520, 220))
        for rows in ([weaker, self.player, self.ball, tied], [tied, self.ball, self.player, weaker]):
            result = merge_ball(*self.frame, iter(rows), detect, min_confidence=0.75)
            self.assertEqual(result, [self.player, self.ball])
        detect.assert_not_called()

    def test_template_players_and_officials_keep_provenance(self):
        tracked = replace(self.player, source="template", confidence=0.6)
        official = replace(self.player, label="referee", temp_track_id="11")
        hoop = replace(self.player, label="hoop", temp_track_id=None)
        rows = [tracked, official, hoop]
        result = merge_ball(*self.frame, rows, min_confidence=0.9)
        self.assertEqual(result[:-1], rows)
        self.assertEqual(result[-1].source, "missing")

    def test_only_rejected_frames_use_detector(self):
        accepted = replace(self.ball, source="fallback", confidence=0.92)
        detect = Mock(return_value=iter([replace(accepted, confidence=0.81), accepted]))
        result = merge_ball(*self.frame, [self.ball, self.player], detect, min_confidence=0.8)
        self.assertEqual(result, [self.player, accepted])
        self.assertIsNone(result[-1].mask_rle)
        self.assertEqual(merge_ball(*self.frame, result, detect, min_confidence=0.8), result)
        detect.assert_called_once_with(*self.frame)

    def test_missing_has_no_invented_coordinates(self):
        gap = Observation(*self.frame, "basketball", None, "missing")
        self.assertEqual(merge_ball(*self.frame, []), [gap])
        for candidates in ([], [replace(self.ball, source="fallback", confidence=0.2)]):
            detect = Mock(return_value=candidates)
            self.assertEqual(merge_ball(*self.frame, [gap], detect, min_confidence=0.8), [gap])
            detect.assert_called_once_with(*self.frame)

    def test_unscored_annotations_survive_threshold(self):
        for source in ("manual", "synthetic"):
            row = replace(self.ball, source=source, timestamp_s=4.7000001, confidence=None)
            self.assertEqual(merge_ball(*self.frame, [row], min_confidence=0.99), [row])

    def test_cross_frame_or_wrong_detector_rows_rejected(self):
        for changes in ({"clip_id": "other"}, {"frame_id": 142}, {"timestamp_s": 4.8}):
            with self.assertRaises(ValueError):
                merge_ball(*self.frame, [replace(self.ball, **changes)])
        with self.assertRaises(ValueError):
            merge_ball(*self.frame, [], Mock(return_value=[self.player]))
        with self.assertRaises(ValueError):
            merge_ball(*self.frame, [], min_confidence=-1)
