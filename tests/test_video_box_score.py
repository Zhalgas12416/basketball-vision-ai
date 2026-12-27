import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

import pyarrow as pa
import pyarrow.parquet as pq

from adapters.base_tracker import Observation
from adapters.track_cache import write_tracks
from adapters.video import VideoFrame
from scripts.basketball_run import run as events
from scripts.video_box_score import export_timeline, rim_ball_fallback


class VideoBoxScoreTests(unittest.TestCase):
    def test_moving_rim_fallback_fills_only_registered_native_gaps(self):
        image = Image.new("RGB", (1280, 720))
        frames = [VideoFrame(i, i/30, image) for i in range(3)]
        primary = Observation("clip", 0, 0., "basketball", (5, 5, 25, 25), "yolox", .9)
        gaps = [Observation("clip", i, i/30, "basketball", None, "missing") for i in (1, 2)]
        sequence = [([], ball) for ball in (primary, *gaps)]
        camera = [{"rim": rim} for rim in ([10., 10., 40., 30.], [1100., 680., 1150., 700.], None)]

        def load(region, threshold, *, counts):
            def detect(clip, frame):
                self.assertEqual(frame.ball_roi, (640, 80, 1280, 720))
                counts.update(calls=1, boxes=1)
                return [Observation(clip, frame.frame_id, frame.timestamp_s, "basketball",
                                    (1100, 680, 1120, 700), "fallback", .8)]
            return detect

        with patch("scripts.video_box_score.iter_frames", return_value=iter(frames)),              patch("adapters.basketball_yolox.load_specialist", side_effect=load):
            counts = rim_ball_fallback(sequence, camera, Path("source.mp4"))
        self.assertEqual(counts, {"calls": 1, "boxes": 1})
        self.assertEqual([ball.source for _, ball in sequence], ["yolox", "fallback", "missing"])
        self.assertIs(sequence[0][1], primary)

    def test_native_timeline_and_events_do_not_require_ground_truth(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            reference = dict(clip_id="clip", frame_id=0, timestamp_s=0., image_size=[120, 120],
                             court_size=[120, 120], units="test", region=[0, 0, 120, 120])
            model = dict(reference=reference, image_to_court=[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
            (path/"calibration.json").write_text(json.dumps(model))
            frames, tracks, players = [], [], []
            for i in range(8):
                t = i/60
                frames.append(dict(frame_id=i, timestamp_s=t, width=120, height=120))
                tracks.append(Observation("clip", i, t, "basketball", (28, 44, 32, 48), "synthetic", 1.))
                players.append(dict(frame_id=i, timestamp_s=t, temp_track_id="D1", box=(10, 10, 50, 110),
                                    original_source="synthetic", confidence_detector=1., team="A", player_id="A#8"))
            write_tracks(path/"tracks.parquet", tracks)
            for name, rows in (("frames", frames), ("team_timeline", players)):
                pq.write_table(pa.Table.from_pylist(rows), path/(name+".parquet"))
            report = export_timeline(path, model, path/"analytics")
            self.assertEqual((report["frames"], report["raw_ball_frames"], report["accepted_ball_frames"]), (8, 8, 8))
            output = events(path/"analytics", path/"events")
            self.assertGreater(output["possession_coverage"]["CONFIRMED_IDENTITY"], 0)
            self.assertEqual(output["confirmed_points"], 0)
            invalid = [dict(frame_id=i, timestamp_s=i/60 + .01) for i in range(8)]
            with self.assertRaisesRegex(ValueError, "native analytics timeline"):
                events(path/"analytics", path/"invalid", camera=(invalid, {}))
