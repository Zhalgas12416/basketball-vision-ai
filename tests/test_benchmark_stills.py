"""Cached benchmark checks without GPU, network, footage or weights."""

from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from scripts import benchmark_stills as bench
from adapters.base_tracker import Observation
from adapters.video import VideoFrame


class StillTests(unittest.TestCase):
    def test_reuse_requires_matching_timeline(self):
        frames = [VideoFrame(416, 7., Image.new("RGB", (960, 600)))]
        rows = [Observation("court_02", 416, 7., "basketball", None, "missing")]
        result = {"frames": 1, "input_size": [960, 600], "source_region": bench.FULL,
                  "primary": {"missing": 1}}
        report = {"clip_id": "court_02", "threshold": bench.BALL_MIN_CONFIDENCE,
                  "source_size": bench.FULL[2:], "stride": 12, "specialist": {"preview": result}}
        with TemporaryDirectory() as temp, patch.object(bench, "score", return_value=result["primary"]):
            path = Path(temp)
            (path / "summary.json").write_text(json.dumps(report))
            bench.write_tracks(path / "specialist_preview.parquet", rows)
            self.assertEqual(bench.previous_specialist(path, "preview", frames)[1], rows)
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                bench.previous_specialist(path, "preview", [VideoFrame(416, 8., frames[0].image)])

    def test_coordinates_use_exact_crop_span(self):
        row = Observation("court_02", 416, 7, "basketball", (0, 0, 213, 213), "sam", .75)
        self.assertEqual(bench.restore(row, (213, 213), bench.ROI).bbox_xyxy, bench.ROI)
        self.assertEqual(bench.restore(row, (960, 600), bench.FULL).bbox_xyxy, (0, 0, 639, 639))

    def test_windows_network_check_fails_closed(self):
        with patch.object(bench.sys, "platform", "win32"), patch.object(bench.subprocess, "run") as run:
            for answer in ("True", "", "unknown"):
                run.return_value.stdout = answer
                with self.assertRaises(RuntimeError):
                    bench.require_disconnected()
            run.return_value.stdout = "False\n"
            bench.require_disconnected()

    def test_only_missing_sam_rows_can_use_fallback(self):
        frames = [VideoFrame(i, i/5, Image.new("RGB", (960, 600))) for i in range(2)]
        primary = Observation("court_02", 0, 0., "basketball", (10, 10, 20, 20), "sam", .9)
        fallback = Observation("court_02", 1, .2, "basketball", (30, 30, 60, 60), "fallback", .8)
        labels = Mock()
        labels.open.side_effect = lambda **kw: StringIO(
            "clip_id,frame_id,u,v\ncourt_02,0,45,45\ncourt_02,1,45,45\n")
        with (patch.object(bench, "require_disconnected") as check,
              patch.object(bench, "LABELS", labels),
              patch.object(bench, "track_sam", return_value=[(frames[0], [primary]), (frames[1], [])])):
            result, rows = bench.run_view(frames, "preview", True, {1: fallback})
        check.assert_called_once()
        self.assertEqual([r.source for r in rows], ["sam", "fallback"])
        self.assertEqual(result["primary"]["hits"], 1)
        self.assertEqual(result["with_native_specialist"]["hits"], 2)
