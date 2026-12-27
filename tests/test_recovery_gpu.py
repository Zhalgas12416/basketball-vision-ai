import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from adapters.base_tracker import Observation
from adapters.track_cache import read_tracks
from adapters.video import VideoFrame
from scripts.recovery_gpu import run_sam, run_vlm


class TestOfflinePasses(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        out = Path(root.name)
        self.args = SimpleNamespace(out=out, clip="clip", start=1, end=2,
                                    prompt="person", chunk=2, checkpoint=None,
                                    model=None, tracks=out/"tracks.parquet", batch=2,
                                    masks=True, video=None)
        self.frames = [VideoFrame(i, i/30, Image.new("RGB", (80, 160))) for i in range(3)]
        self.row = dict(frame_id=1, timestamp_s=1/30, temp_track_id="D1",
                        x1=10, y1=10, x2=70, y2=140, provenance="RECOVERED")

    def test_person_only_and_missing_frame(self):
        def fake(frames, clip, checkpoint, **options):
            self.assertEqual(options["targets"], ("player",))
            for f in frames:
                rows = [Observation(clip, 1, 1/30, "player", (10, 10, 70, 140), "sam", .8)]
                yield f, rows if f.frame_id == 1 else []
        with patch("scripts.recovery_gpu.iter_frames", return_value=(f for f in self.frames)), \
                patch("scripts.recovery_gpu.track_sam", side_effect=fake):
            run_sam(self.args, {})
        self.assertEqual(json.loads((self.args.out/"sam.json").read_text()),
                         {"1": [[10, 10, 70, 140, .8]], "2": []})
        self.assertEqual(len(list(read_tracks(self.args.out/"masks.parquet"))), 1)

    def test_number_preserves_leading_zero_and_skips_predictions(self):
        rows = [self.row, dict(self.row, temp_track_id="D2", provenance="PREDICTED"),
                dict(self.row, temp_track_id="D3", x2=17)]
        pq.write_table(pa.Table.from_pylist(rows), self.args.tracks)
        with patch("scripts.recovery_gpu.iter_frames", return_value=(f for f in self.frames)), \
                patch("scripts.recovery_gpu.load_smolvlm", return_value=lambda images:["01"]*len(images)):
            run_vlm(self.args, {})
        with (self.args.out/"vlm.csv").open() as f:
            self.assertEqual(list(csv.reader(f))[1:], [["1","D1","01"], ["1","D3",""]])

    def test_reject_time_mismatch(self):
        pq.write_table(pa.Table.from_pylist([dict(self.row,timestamp_s=2.)]), self.args.tracks)
        with patch("scripts.recovery_gpu.iter_frames", return_value=(f for f in self.frames)), \
                patch("scripts.recovery_gpu.load_smolvlm"), self.assertRaisesRegex(ValueError, "timestamp"):
            run_vlm(self.args, {})
