"""Online ROI tests. No model downloads or private frames."""

import csv
from dataclasses import replace
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from adapters.ball_crop import BallCrop
from adapters.ball_detector import merge_ball
from adapters.base_tracker import Observation
from adapters.color_ball import load_color_ball
from adapters.track_cache import read_tracks
from adapters.video import VideoFrame
from configs.demo import demo_inputs
from main import main
from visualization.review import read_review


def sample(i, t, x=None, color=(81, 53, 44)):
    image = Image.new("RGB", (960, 600), "gray")
    if x is not None:
        ImageDraw.Draw(image).ellipse((x-16, 84, x+15, 115), color)
    return VideoFrame(i, t, image)


def measurement(i, t, x, y=100):
    return Observation("demo", i, t, "basketball", (x-1, y-1, x+1, y+1), "fallback", .8)


class CropTests(unittest.TestCase):
    def setUp(self):
        self.seed = (0, 0, 200, 200)
        self.crop = BallCrop(self.seed, (960, 600))

    def test_timestamps_lead_and_dead_band(self):
        self.assertEqual(self.crop.plan([sample(0, 0)])[0].ball_roi, self.seed)
        self.crop.observe(measurement(0, 0, 110))
        self.assertEqual(self.crop.plan([sample(5, .1)])[0].ball_roi, self.seed)
        self.crop.observe(measurement(5, .1, 150))
        # (150 - 110) / .1 = 400 px/s. At .15 s the forecast is u = 170.
        self.assertEqual(self.crop.plan([sample(12, .15)])[0].ball_roi, (70, 0, 270, 200))
        self.crop.observe(Observation("demo", 12, .15, "basketball", None, "missing"))
        self.assertEqual(self.crop.last, (.1, 150, 100))

    def test_edges_and_invalid_dimensions(self):
        self.crop.observe(measurement(0, 0, 955, 597))
        self.assertEqual(self.crop.plan([sample(1, .1)])[0].ball_roi, (760, 400, 960, 600))
        with self.assertRaises(ValueError):
            BallCrop((0, 0, 1000, 100), (960, 600))
        with self.assertRaises(ValueError):
            self.crop.plan([VideoFrame(2, .2, Image.new("RGB", (500, 600)))])
        with self.assertRaisesRegex(ValueError, "advancing"):
            self.crop.plan([sample(1, .1), sample(2, .05)])

    def test_static_candidate_loses_to_lower_scoring_real_ball_in_moving_window(self):
        self.crop.filter_sam(sample(0, 0, 210), [])
        for i in (1, 2):
            frame = replace(sample(i, i/10, 210), ball_roi=(180, 0, 380, 200))
            # The real ball comes to rest. It still differs from the starting image.
            ImageDraw.Draw(frame.image).ellipse((285, 85, 315, 115), (60, 35, 30))
            mural = replace(measurement(i, i/10, 210), source="sam", confidence=.95)
            ball = replace(measurement(i, i/10, 300), source="sam", confidence=.6)
            kept = self.crop.filter_sam(frame, [mural, ball])
            self.assertEqual(merge_ball("demo", i, i/10, kept), [ball])
        self.assertEqual(self.crop.static_rejections, 2)

    def test_single_measurement_holds_chunk_unless_close_to_edge(self):
        self.crop.observe(measurement(0, 0, 160))
        chunk = [sample(1, .1), sample(2, .2)]
        self.assertEqual([f.ball_roi for f in self.crop.plan(chunk)], [self.seed]*2)
        self.assertEqual(self.crop.mode, "hold")
        self.crop.observe(measurement(1, .1, 161))
        self.assertGreater(self.crop.plan([sample(2, .2), sample(3, .3)])[0].ball_roi[0], 0)
        other = BallCrop(self.seed, (960, 600))
        other.observe(measurement(0, 0, 195))
        self.assertGreater(other.plan(chunk)[0].ball_roi[0], 0)

    def test_coverage_uses_exclusive_edges_and_skips_confirmed_absence(self):
        from scripts import benchmark_stills
        folder = Path(self.enterContext(TemporaryDirectory()))
        trace, labels = folder / "trace.csv", folder / "labels.csv"
        trace.write_text("frame_id,left,top,right,bottom\n1,100,20,300,220\n2,200,20,400,220\n")
        labels.write_text("clip_id,frame_id,u,v\ndemo,1,100,20\ndemo,2,400,20\ndemo,3,,\n")
        with patch.object(benchmark_stills, "LABELS", labels):
            self.assertEqual(benchmark_stills.crop_coverage(trace),
                             {"visible_inside": 1, "outside_frame_ids": [2]})

    def test_dynamic_cli_requires_one_consistent_initial_area(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        marks = root / "marks.json"
        marks.write_text(json.dumps(demo_inputs()[0]))
        for args in ([], ["--ball-color-roi", "0", "0", "200", "200",
                          "--specialist-roi", "10", "10", "210", "210"]):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(["track", "demo", str(marks), "--tracker", "yolox", "--end", "2",
                      "--dynamic-ball", *args, "--out", str(root / "out")])
        self.assertFalse((root / "out").exists())

    def test_recovery_visits_far_corner_and_resets_velocity(self):
        self.crop.observe(measurement(0, 0, 50))
        self.crop.observe(measurement(1, .1, 80))
        for i in range(1, 100):
            a, b = self.crop.plan([sample(2*i, i), sample(2*i+1, i+.1)])
            self.assertEqual(self.crop.mode, "search")
            self.assertEqual(a.ball_roi, b.ball_roi)
            if a.ball_roi == (760, 400, 960, 600):
                break
        else:
            self.fail("Tile scan missed the far corner")
        self.crop.observe(measurement(2*i, i, 880, 530))
        self.assertEqual(self.crop.velocity, (0, 0))
        self.assertEqual(self.crop.plan([sample(2*i+2, i+.2)])[0].ball_roi, a.ball_roi)
        self.assertEqual(self.crop.mode, "follow")

    def test_color_memory_rebases_after_motion(self):
        detect = load_color_ball(self.seed)
        first, = self.crop.plan([sample(0, 0, 165)])
        row, = detect("demo", first)
        self.crop.observe(row)
        second, = self.crop.plan([sample(1, .02, 170, (70, 54, 42))])
        self.assertNotEqual(first.ball_roi, second.ball_roi)
        weak, = detect("demo", second)
        self.assertAlmostEqual(weak.bbox_xyxy[0], 154, delta=3)

    def test_cli_follows_ball_beyond_seed_and_preserves_gap(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        spec, seeds = demo_inputs()
        marks, seed_file = root / "marks.json", root / "seeds.json"
        marks.write_text(json.dumps(spec))
        seed_file.write_text(json.dumps(seeds))
        frames = [sample(i, i/10, None if i == 5 else 90 + i*34) for i in range(12)]
        out = root / "result"
        with (patch("main.iter_frames", return_value=(f for f in frames)),
              patch("main.track_players", return_value=((f, []) for f in frames)),
              redirect_stdout(StringIO())):
            main(["track", "demo", str(marks), str(seed_file), "--end", "2",
                  "--ball-color-roi", "0", "0", "200", "200", "--dynamic-ball", "--out", str(out)])
        rows = list(read_tracks(out / "tracks.parquet"))
        self.assertEqual([r.frame_id for r in rows if r.bbox_xyxy is None], [5])
        self.assertAlmostEqual(rows[-1].bbox_xyxy[0], 90+11*34-16, delta=3)
        with (out / "ball_crops.csv").open() as stream:
            trace = list(csv.DictReader(stream))
        self.assertEqual(len(trace), 12)
        self.assertGreater(int(trace[-1]["left"]), 200)
        preview = read_review(out / "review.html")["frames"]
        self.assertEqual(preview[-1]["ball_roi"][0], int(trace[-1]["left"]))
        self.assertIsNone(preview[5]["ball"])
