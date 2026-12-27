import unittest

from events.possession_temporal import infer
from events.ball_player_association import features
from scripts.possession_evaluation import simulation, score


class TestContinuity(unittest.TestCase):
    def setUp(self):
        self.frames, self.labels = simulation("gap")

    def test_bounded_gap_and_recovery(self):
        out = infer(self.frames)
        self.assertEqual(out[25]["state"], "CONTROL_GRACE")
        self.assertIsNone(out[34]["controller"])
        self.assertEqual(out[36]["controller"], "one")
        self.assertEqual(out[65]["state"], "UNASSIGNED")

    def test_predicted_cannot_lock(self):
        for f in self.frames:
            f["accepted"] = False
        for policy in ("time","patch","decay","hmm","viterbi","dribble"):
            self.assertFalse(any(r["controller"] for r in infer(self.frames,policy=policy)))

    def test_rival_after_early_mistake(self):
        frames,_ = simulation("switch")
        out = infer(frames)
        self.assertIsNone(out[25]["controller"])
        self.assertEqual(out[26]["controller"], "other")
        self.assertEqual(out[36]["controller"], "one")
        stats = score(frames,out,self.labels)
        self.assertGreater(stats["wrong"],0)
        self.assertEqual(stats["switches"],2)

    def test_persistent_id_survives_temp_change(self):
        for f in self.frames[12:]:
            f["people"][0]["temp"] = "fragment"
        self.assertEqual(infer(features(self.frames))[12]["controller"],"one")

    def test_ambiguous_never_forced(self):
        frames,_ = simulation("crowd")
        self.assertEqual(infer(frames)[25]["state"],"CONTESTED")
        frames[25]["people"][1]["official"] = True
        self.assertEqual(infer(features(frames))[25]["state"],"EXCLUDED")

    def test_actual_timestamp_lock_and_reset(self):
        frames = self.frames[:4]
        for f,t in zip(frames,[0,.01,.034,.6]):
            f["timestamp_s"] = t
        out = infer(frames)
        self.assertEqual([r["controller"] for r in out],[None,None,"one",None])
        frames[-1]["timestamp_s"] = .034
        with self.assertRaises(ValueError):
            infer(frames)

    def test_baseline_unchanged(self):
        out = infer(self.frames,policy="baseline")
        for a,f in zip(out,self.frames):
            self.assertEqual(a["state"],f["base"]["state"])
            self.assertEqual(a["controller"],f["base"]["controller"])

    def test_dribble_is_bounded(self):
        frames,truth = simulation("dribble")
        result = infer(frames,policy="dribble")
        self.assertGreater(score(frames,result,truth)["exact"],score(frames,infer(frames),truth)["exact"])
        self.assertIsNone(result[65]["controller"])

    def test_appearance_support_expires(self):
        for f in self.frames[20:]:
            f.update(people=[],features=[],accepted=False,patch={"one":.99})
        out = infer(self.frames,policy="patch")
        self.assertEqual(out[30]["state"],"CONTROL_GRACE")
        self.assertIsNone(out[45]["controller"])
