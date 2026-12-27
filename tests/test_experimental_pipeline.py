from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image

from adapters.base_tracker import Observation
from adapters.video import VideoFrame
from scripts.experimental_pipeline import evidence, jersey_stage, run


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
        with patch("scripts.experimental_pipeline.build_reader") as build:
            result = jersey_stage(rows, [frame])
        build.return_value.assert_not_called()
        self.assertEqual(result["reader_calls"], 0)
        self.assertEqual([r["team"] for r in rows], ["AMBIGUOUS", "A"])
        self.assertEqual([r["player_id"] for r in rows], ["D1", "D2"])

    def test_jersey_spacing_controls_attempts_on_native_timestamps(self):
        image = Image.new("RGB", (80, 100))
        frames = [VideoFrame(i, t, image) for i, t in enumerate((2., 2.03, 2.07, 2.14, 2.19))]
        rows = [dict(clip_id="clip", frame_id=f.frame_id, timestamp_s=f.timestamp_s,
                     box=(5, 5, 50, 98), x1=5, y1=5, x2=50, y2=98,
                     team="A", temp_track_id="D1", calibration=False) for f in frames]
        with patch("scripts.experimental_pipeline.build_reader") as build:
            build.return_value.return_value = dict(number="15", confidence=.95)
            default_rows = [dict(row) for row in rows]
            dense_rows = [dict(row) for row in rows]
            jersey_stage(default_rows, frames)
            jersey_stage(dense_rows, frames, read_spacing=.06)
        self.assertEqual([r["frame_id"] for r in default_rows if r["number_read"]], [0, 3])
        self.assertEqual([r["frame_id"] for r in dense_rows if r["number_read"]], [0, 2, 3])

    def test_guarded_readers_try_light_only_when_dark_abstains(self):
        frame = VideoFrame(4, 2., Image.new("RGB", (160, 100)))
        base = dict(clip_id="clip", frame_id=4, timestamp_s=2., team="A", calibration=False,
                    box=(5, 5, 50, 98), x1=5, y1=5, x2=50, y2=98)
        rows = [dict(base, temp_track_id="D1"), dict(base, temp_track_id="D2")]
        with patch("scripts.experimental_pipeline.build_reader") as dark, patch("scripts.experimental_pipeline.read_light") as light:
            dark.return_value.side_effect = [dict(number="15", confidence=.9), dict(number=None, confidence=0.)]
            light.return_value = ("4", .94, .2)
            jersey_stage(rows, [frame], guarded_readers=True)
        light.assert_called_once()
        self.assertEqual([(r["number_read"], r["reader_method"]) for r in rows], [("15", "dark"), ("4", "light")])

    def test_light_reader_can_sample_between_dark_attempts(self):
        image = Image.new("RGB", (80, 100))
        frames = [VideoFrame(i, t, image) for i, t in enumerate((2., 2.04, 2.08, 2.12))]
        rows = [dict(clip_id="clip", frame_id=f.frame_id, timestamp_s=f.timestamp_s,
                     box=(5, 5, 50, 98), x1=5, y1=5, x2=50, y2=98,
                     team="B", temp_track_id="D1", calibration=False) for f in frames]
        with patch("scripts.experimental_pipeline.build_reader") as dark, patch("scripts.experimental_pipeline.read_light") as light:
            dark.return_value.side_effect = [dict(number=None, confidence=0.), dict(number="11", confidence=.93)]
            light.return_value = ("4", .94, .2)
            audit = jersey_stage(rows, frames, read_spacing=.06, guarded_readers=True, light_read_spacing=.03)
        self.assertEqual([(r["number_read"], r["reader_method"]) for r in rows],
                         [("4", "light"), ("4", "light"), ("11", "dark"), ("4", "light")])
        self.assertEqual((audit["reader_calls"], audit["light_reader_calls"]), (2, 3))

    def test_pipeline_rejects_invalid_jersey_spacing_before_io(self):
        paths = [Path("unused")] * 3
        with self.assertRaisesRegex(ValueError, "requires --jerseys"):
            run(*paths, 0., 1., .5, jersey_read_spacing=.06)
        with self.assertRaisesRegex(ValueError, "requires --guarded-jersey-readers"):
            run(*paths, 0., 1., .5, jerseys=True, light_read_spacing=.03)
        for invalid in (0., -.06, float("inf"), float("nan")):
            with self.subTest(spacing=invalid):
                with self.assertRaisesRegex(ValueError, "positive, finite"):
                    run(*paths, 0., 1., .5, jerseys=True, jersey_read_spacing=invalid)
                with self.assertRaisesRegex(ValueError, "positive, finite"):
                    run(*paths, 0., 1., .5, jerseys=True, guarded_readers=True, light_read_spacing=invalid)
