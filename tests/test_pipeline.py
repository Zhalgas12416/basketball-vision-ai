"""Exercise the CLI on temporary files with no models or private footage."""

import csv
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from adapters.track_cache import read_tracks
from main import main


def positions(folder):
    with (folder / "positions.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))

    def cli(self, folder, *args):
        out = self.root / folder
        main([*map(str, args), "--out", str(out)])
        return out

    def test_demo_cache_and_embedded_review(self):
        demo = self.cli("demo", "demo")
        stats = json.loads((demo / "summary.json").read_text(encoding="utf-8"))
        rows = list(read_tracks(demo / "tracks.parquet"))
        balls = [r for r in rows if r.label == "basketball"]
        self.assertEqual([r.frame_id for r in balls], list(range(48)))
        self.assertEqual([r.frame_id for r in balls if r.bbox_xyxy], list(range(18, 30)))
        self.assertEqual(stats["rows"], len(rows))
        self.assertEqual(stats["positions"], len(positions(demo)))
        self.assertEqual(stats["positions"], 96)
        html = (demo / "review.html").read_text(encoding="utf-8")
        data = json.loads(html.split('id="data">')[1].split("</script>")[0])
        self.assertEqual(len(data["frames"]), stats["preview_frames"])
        self.assertTrue(any(f["ball"] is not None for f in data["frames"]))
        self.assertTrue(data["frames"][0]["jpeg"].startswith("/9j/"))

    def test_clip_to_projection_then_reproject_without_video(self):
        video = self.root / "test clip.gif"
        patch = Image.fromarray(np.random.default_rng(3).integers(0, 255, (20, 20), dtype="uint8"))
        frames = [Image.new("L", (160, 100)) for _ in range(6)]
        for i, image in enumerate(frames):
            image.paste(patch, (36 + 4 * i, 40))
        frames[0].save(video, save_all=True, append_images=frames[1:], duration=100)
        ref = self.cli("ref", "reference", video, "--at", 0.1)
        spec = json.loads((ref / "reference.json").read_text(encoding="utf-8"))
        self.assertEqual(spec, {"frame_id": 1, "timestamp_s": 0.1, "image_size": [160, 100]})
        # 10 px per floor unit. The two sampled feet straddle the region's right edge.
        spec.update(clip_id="test", units="m", court_size=[14, 8], region=[0, 0, 4.5, 8],
                    landmarks=[{"name": str(i), "xy": [x, y], "uv": [10 + x * 10, 90 - y * 10]}
                               for i, (x, y) in enumerate([(0, 0), (14, 0), (14, 8), (0, 8)])])
        marks = self.root / "marks.json"
        marks.write_text(json.dumps(spec), encoding="utf-8")
        fit = self.cli("fit", "calibrate", ref / "reference.png", marks)
        with Image.open(fit / "overlay.png") as overlay:
            self.assertGreater(overlay.width, 160)
            overlay.verify()
        seeds = self.root / "seeds.json"
        seeds.write_text('{"P1":[40,40,60,60]}', encoding="utf-8")
        run = self.cli("track", "track", video, marks, seeds, "--end", 0.5, "--every", 2)
        points = positions(run)
        self.assertEqual([p["frame_id"] for p in points], ["1", "3"])
        self.assertEqual([p["inside_region"] for p in points], ["True", "False"])
        np.testing.assert_allclose([[float(p["X"]), float(p["Y"])] for p in points],
                                   [[4, 3], [4.8, 3]])

        video.unlink()  # The decoder is closed and replay must consume only the cache.
        spec["court_size"][0] *= 2
        for mark in spec["landmarks"]:
            mark["xy"][0] *= 2
        marks.write_text(json.dumps(spec), encoding="utf-8")
        replay = self.cli("replay", "reproject", run / "tracks.parquet", marks)
        revised = positions(replay)
        np.testing.assert_allclose([float(p["X"]) for p in revised], [8, 9.6])
        self.assertEqual([p["foot_u"] for p in revised], [p["foot_u"] for p in points])

    def test_failed_run_leaves_no_partial_results_or_overwrites(self):
        demo = self.cli("existing", "demo")
        cache = demo / "tracks.parquet"
        before = cache.read_bytes()
        marks = demo / "landmarks.json"
        other = json.loads(marks.read_text(encoding="utf-8"))
        other["clip_id"] = "another clip"
        wrong = demo / "wrong.json"
        wrong.write_text(json.dumps(other), encoding="utf-8")
        for target, source in (("replay", wrong), ("existing", marks)):
            with (self.subTest(target=target), redirect_stderr(StringIO()),
                  self.assertRaises(SystemExit) as error):
                self.cli(target, "reproject", cache, source)
            self.assertEqual(error.exception.code, 2)
        self.assertEqual(list(self.root.iterdir()), [demo])
        self.assertEqual(cache.read_bytes(), before)

    def test_reproject_requires_the_same_reference_frame(self):
        demo = self.cli("demo", "demo")
        spec = json.loads((demo / "landmarks.json").read_text(encoding="utf-8"))
        edited = self.root / "edited.json"
        for key, value in (("image_size", [1920, 1200]), ("frame_id", 1), ("timestamp_s", 1.0)):
            edited.write_text(json.dumps({**spec, key: value}), encoding="utf-8")
            with self.subTest(key=key), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.cli("bad", "reproject", demo / "tracks.parquet", edited)
            self.assertFalse((self.root / "bad").exists())
