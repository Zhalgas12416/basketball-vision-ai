import unittest
from unittest.mock import patch

from PIL import Image

from adapters.base_tracker import Observation
from adapters.video import VideoFrame
from experimental_pipeline import evidence, jersey_stage


class ExperimentalPipelineTest(unittest.TestCase):
    def test_native_evidence_keeps_track_box_and_calibration_uses_pts(self):
        image = Image.new("RGB", (160, 100), (50, 60, 70))
        frame = VideoFrame(460, 8.0, image)
        later = VideoFrame(468, 8.4, image)
        box = (10., 15., 35., 75.)
        rows, _, _, tracks, timeline = evidence(
            [(f, [Observation("clip", f.frame_id, f.timestamp_s, "player", box,
                              "yolox", confidence=.85, temp_track_id="D1")])
             for f in (frame, later)],
            {"policy": {"feature": "core_shorts"}}, .3,
        )
        self.assertEqual([r["calibration"] for r in rows], [True, False])
        self.assertEqual([r["box"] for r in rows], [box, box])
        self.assertEqual([r.temp_track_id for r in tracks], ["D1", "D1"])
        self.assertEqual([r["timestamp_s"] for r in timeline], [8., 8.4])

    def test_jersey_stage_skips_uncertain_and_calibration_rows(self):
        frame = VideoFrame(4, 2., Image.new("RGB", (160, 100)))
        base = dict(clip_id="clip", frame_id=4, timestamp_s=2., box=(5, 5, 50, 98),
                    x1=5, y1=5, x2=50, y2=98)
        rows = [
            dict(base, team="AMBIGUOUS", temp_track_id="D1", calibration=False),
            dict(base, team="A", temp_track_id="D2", calibration=True),
        ]
        with patch("experimental_pipeline.build_reader") as build:
            result = jersey_stage(rows, [frame])
        build.return_value.assert_not_called()
        self.assertEqual(result["reader_calls"], 0)
        self.assertEqual([r["team"] for r in rows], ["AMBIGUOUS", "A"])
        self.assertEqual([r["player_id"] for r in rows], ["D1", "D2"])
