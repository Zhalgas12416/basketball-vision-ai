import itertools
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import av
from PIL import Image

from evaluation.studio_session import Session, prepare, windows


class StudioTests(unittest.TestCase):
    def test_nonoverlap(self):
        for seed in range(25):
            cuts = windows(45, 10, 4, seed)
            self.assertEqual(cuts, windows(45, 10, 4, seed))
            self.assertTrue(all(b - a >= 4 for a, b in itertools.pairwise(cuts)))
            self.assertTrue(0 <= cuts[0] and cuts[-1] <= 41)
        with self.assertRaises(ValueError):
            windows(10, 4, 3, 0)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def game(self):
        path = self.folder / "game.mp4"
        with av.open(str(path), "w") as v:
            s = v.add_stream("libx264rgb", rate=10)
            s.codec_context.width, s.codec_context.height, s.codec_context.pix_fmt = (
                64,
                48,
                "rgb24",
            )
            s.codec_context.options = {"crf": "0"}
            for i in range(60):
                f = av.VideoFrame.from_image(Image.new("RGB", (64, 48), (i, 140, 200)))
                f.pts = i
                f.time_base = Fraction(1, 10)
                for packet in s.encode(f):
                    v.mux(packet)
            for packet in s.encode():
                v.mux(packet)
        return path

    def test_clips_and_original_keys(self):
        game = self.game()
        p = prepare(game, 2, 2, 3, root=self.folder, seed=2)
        session = Session(p)
        self.assertEqual(len(session.tasks), 14)
        with av.open(str(game)) as v:
            frames = {f.pts: f.to_image().tobytes() for f in v.decode(video=0)}
        seen = set()
        for clip in session.doc["clips"]:
            with av.open(str(p.parent / clip["file"])) as v:
                for t, f in zip(clip["source_pts"], v.decode(video=0), strict=True):
                    self.assertEqual(frames[t], f.to_image().tobytes())
                    self.assertNotIn(t, seen)
                    seen.add(t)
        self.assertEqual(len(seen), 40)

    def test_roundtrip_and_recovery(self):
        p = prepare(self.game(), 1, 2, 5, root=self.folder, seed=5)
        s = Session(p)
        s.mark(0, "visible", 30, 25)
        s.mark(1, "partial", 0, 0, 9)
        s.mark(2, "occluded")
        s.mark(3, "unresolved")
        self.assertIsNone(Session(p).first_open())
        s.mark(2, "absent")
        self.assertEqual(s.undo(), 2)
        self.assertEqual(Session(p).doc["labels"]["2"]["state"], "occluded")
        s.undo()
        self.assertEqual(Session(p).first_open(), 3)
        self.assertIsNone(json.loads(p.read_text())["labels"]["0"]["diameter"])
        for args in [
            ("visible", 64, 0),
            ("partial", 2, 48),
            ("absent", 3, 4),
            ("visible", 3, 4, -1),
        ]:
            with self.assertRaises(ValueError):
                s.mark(0, *args)

    def test_failed_run_keeps_original(self):
        game = self.game()
        with self.assertRaises(ValueError):
            prepare(game, 6, 4, root=self.folder)
        self.assertEqual(list(self.folder.iterdir()), [game])
