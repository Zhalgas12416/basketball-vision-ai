import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
from PIL import Image

from visualization.timeline import render


class TimelineTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.source = self.out / "variable.gif"
        images = [Image.new("RGB", (320, 200), (i*10, 20, 30)) for i in range(4)]
        images[0].save(self.source, save_all=True, append_images=images[1:],
                       duration=[80, 120, 40, 40])
        self.frames = [dict(frame_id=i, timestamp_s=t, state="controlled", controller="D4")
                       for i, t in enumerate([.08, .20, .24], 1)]
        self.players = [dict(f, player_id="D4", team="A", X=.5, Y=1, x1=20, y1=60,
                             x2=60, y2=180, inside_region=False) for f in self.frames]
        self.balls = [dict(f, raw_u=120, raw_v=80, u=130, v=80, vu=70, vv=0,
                           au=0, av=0, cov_uu=36, cov_uv=3, cov_vv=16,
                           provenance="observed") for f in self.frames]
        self.balls[-1].update(u=None, v=None, raw_u=None, raw_v=None, provenance="missing")
        self.ref = dict(court_size=[3, 2], units="lane units", region=[1, 0, 2, 1])

    def run_render(self):
        render(self.source, self.out, self.frames, self.players, self.balls, self.ref, {1: (118, 82)})

    def test_decoded_interval_and_overlays(self):
        self.run_render()
        with av.open(str(self.out / "annotated_tracking.mp4")) as clip:
            frames = list(clip.decode(video=0))
        np.testing.assert_allclose([f.time for f in frames], [0, .12, .16], atol=1e-5)
        first, _, last = [f.to_ndarray(format="rgb24") for f in frames]
        self.assertGreater(first[360, 540, 0], 180)  # raw cross
        self.assertGreater(first[348, 585, 1], 150)  # reconstructed ring
        self.assertLess(last[340:380, 520:610].max(), 100)
        self.assertGreater(first[500, 90, 2], 150)  # player box
        self.assertGreater(first[675, 1548, 2], 150)  # projected foot
        for name in ("trajectory", "error_vs_labels", "motion", "uncertainty"):
            with Image.open(self.out / f"{name}.png") as plot:
                plot.verify()

    def test_rejects_wrong_source_time(self):
        self.frames[1]["timestamp_s"] += .01
        with self.assertRaises(ValueError):
            self.run_render()

    def test_rejects_short_source(self):
        self.frames.append(dict(self.frames[-1], frame_id=4, timestamp_s=.28))
        self.balls.append(dict(self.balls[-1], frame_id=4, timestamp_s=.28))
        with self.assertRaises(ValueError):
            self.run_render()
