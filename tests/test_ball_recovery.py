"""Temporal color recovery on synthetic native crops, without weights or recordings."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock

from PIL import Image, ImageDraw

from adapters.ball_recovery import recover_ball
from adapters.base_tracker import Observation


def ball(i, t, x=None):
    if x is None:
        return Observation("a", i, t, "basketball", None, "missing")
    return Observation("a", i, t, "basketball", (x-16, 184, x+16, 216), "sam", .91)


def raster(*centres, left=100):
    image = Image.new("RGB", (320, 200), "gray")
    for x in centres:
        ImageDraw.Draw(image).ellipse((x-left-16, 84, x-left+15, 115), (81, 53, 44))
    return image, (left, 100)


class RecoveryTests(TestCase):
    def test_bridge_uses_timestamps_and_pixel_evidence_not_midpoint(self):
        rows = [ball(0, 0, 160), ball(12, .1), ball(14, .4, 360)]
        # Forecast u=210. The nearby ball at 219 is the measurement.
        read = Mock(return_value=raster(219, 340))
        result, log = recover_ball(rows, read)
        read.assert_called_once_with(rows[1])
        self.assertEqual(log[12]["centre"], (210, 200))
        self.assertEqual(log[12]["reason"], "bridge")
        self.assertAlmostEqual(result[1].bbox_xyxy[0]+16, 219, delta=2)
        self.assertEqual(result[1].source, "fallback")
        self.assertIs(result[0], rows[0])
        self.assertIs(result[2], rows[2])
        self.assertIsNone(rows[1].bbox_xyxy)

    def test_no_pixels_no_measurement_even_when_bracketed(self):
        rows = [ball(1, 0, 180), ball(2, .2), ball(3, .4, 210)]
        for crop in (raster(), raster(340)):
            result, log = recover_ball(rows, lambda r: crop)
            self.assertEqual(result, rows)
            self.assertEqual(log[2]["reason"], "weak_evidence")

    def test_pair_uses_source_motion_even_when_crop_moves(self):
        rows = [ball(0, 0), ball(1, .2), ball(2, .4, 280)]
        for sequence in (rows, [ball(0, 0, 180), ball(1, .2), ball(2, .4)]):
            def read(row):
                return raster(200 + 30*row.frame_id, left=100 + 30*row.frame_id)

            result, log = recover_ball(sequence, read)
            self.assertTrue(all(r.bbox_xyxy for r in result))
            self.assertEqual([d["reason"] for d in log.values()], ["edge_pair"]*2)

    def test_stationary_logo_or_single_edge_peak_cannot_extend_track(self):
        rows = [ball(1, 0, 180), ball(2, .2), ball(3, .4)]
        for seq in (rows, rows[:2]):
            result, _ = recover_ball(seq, lambda r: raster(220, left=40*r.frame_id))
            self.assertEqual(result, seq)

    def test_no_recursive_extension_or_recovery_without_anchors(self):
        rows = [ball(0, 0, 200), ball(1, .2), ball(2, .4), ball(3, .8)]
        result, log = recover_ball(rows, lambda r: raster(200+20*r.frame_id))
        self.assertEqual(log[2]["reason"], "edge_pair")
        self.assertIs(result[-1], rows[-1])
        read = Mock()
        for seq in (rows[1:], [rows[0], rows[1], ball(4, 1, 220)]):
            self.assertEqual(recover_ball(seq, read)[0], seq)
        read.assert_not_called()

    def test_reject_mixed_or_reordered_tracks(self):
        first = ball(1, .1, 200)
        for other in (replace(first, frame_id=2), ball(1, .2),
                      replace(ball(2, .2), clip_id="b"), replace(first, label="player")):
            with self.assertRaises(ValueError):
                recover_ball([first, other], Mock())
