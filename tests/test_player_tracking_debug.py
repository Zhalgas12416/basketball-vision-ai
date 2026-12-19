from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import av
import numpy as np
from PIL import Image

from visualization.player_tracking_debug import render


class TrackingVideoTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.path = self.out / "variable.gif"
        images = [Image.new("RGB",(320,200),(10*i,40,70)) for i in range(4)]
        images[0].save(self.path,save_all=True,append_images=images[1:],duration=[80,120,40,40])
        self.truth = [dict(frame_id=str(i),subject="T#8",visibility="visible",
                           x1=120,y1=30,x2=160,y2=170) for i in range(1,4)]
        self.rows = [dict(frame_id=i,timestamp_s=t,temp_track_id="D9",player_id="T#8",
                          live_id="D9",team="T",confidence=.7,identity_confidence=.9,
                          x1=120,y1=30,x2=160,y2=170,original_id="D9",original_box=None,
                          association_cost=None,number_read="8",provenance="RECOVERED",
                          reason="region") for i,t in [(1,.08),(3,.24)]]

    def test_sparse_interval_and_pts(self):
        render(self.path,self.out,self.rows,self.truth,2,3,"T#8")
        for name,times in (("annotated_player_tracking",[0,.12,.16]),("a2_recovery_review",[0,.16])):
            with av.open(str(self.out/(name+".mp4"))) as src:
                np.testing.assert_allclose([f.time for f in src.decode(video=0)],times,atol=1e-5)
        for name in ("track_continuity","tracking_confidence","jersey_evidence"):
            with Image.open(self.out/(name+".png")) as img:
                img.verify()

    def test_wrong_pts(self):
        self.rows[0]["timestamp_s"] += .1
        with self.assertRaisesRegex(ValueError,"Timestamp mismatch"):
            render(self.path,self.out,self.rows,self.truth,2,3,"T#8")
