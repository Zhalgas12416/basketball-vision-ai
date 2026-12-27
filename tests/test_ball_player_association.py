import unittest

import numpy as np

from events.ball_player_association import follow, optical, ranked
from events.possession_temporal import infer
from scripts.possession_evaluation import simulation, score


class AssociationTests(unittest.TestCase):
    def test_image_translation(self):
        image = np.random.default_rng(0).integers(0,256,(240,240),dtype=np.uint8)
        points = np.array([(x,y) for x in (90,100,110) for y in (90,100,110)],np.float32)
        result = follow(np.roll(image,3,axis=1),image,{"a":(points,1.,100)})
        np.testing.assert_allclose(result["a"][0],points+[3,0],atol=.2)

    def test_flow_cannot_lock_or_last_forever(self):
        frames,_ = simulation("gap")
        for f in frames[12:]:
            f.update(people=[],features=[],accepted=False,flow={"one":.1})
        result = infer(frames,policy="flow")
        self.assertEqual(result[23]["state"],"CONTROL_GRACE")
        self.assertEqual(result[31]["state"],"MISSING")
        self.assertFalse(any(x["controller"] for x in infer(frames[12:],policy="flow")))

    def test_no_anchor(self):
        f = dict(accepted=False,timestamp_s=0.)
        _,seeds = optical(np.zeros((64,64,3),np.uint8),f,None,{})
        self.assertEqual(seeds,{})
        self.assertEqual(f["flow"],{})

    def test_one_frame_spike(self):
        frames,labels = simulation("spike")
        self.assertEqual(score(frames,infer(frames),labels)["fp"],0)
        self.assertEqual(score(frames,infer(frames,lock=0.),labels)["fp"],1)

    def test_uncertainty_increases_cost(self):
        frames,_ = simulation("noise")
        for f in frames:
            self.assertGreater(ranked(f,"uncertainty")[0][0],ranked(f,"chest")[0][0])
