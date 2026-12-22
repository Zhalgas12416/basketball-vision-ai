import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from adapters.base_tracker import Observation
from adapters.track_cache import write_tracks
from basketball_run import run as events
from video_box_score import export_timeline


class VideoBoxScoreTests(unittest.TestCase):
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
