import unittest

from adapters.base_tracker import Observation
from scripts.recovery_metrics import _replay, score


def ref(i, subject="A#7", x=0):
    return dict(frame_id=str(i),subject=subject,team=subject[0],number=subject[2:],
                x1=x,y1=10,x2=x+30,y2=110,visibility="visible")


def track(i, pid="D1", tid="D1", x=0):
    return dict(frame_id=i, timestamp_s=i*.05, player_id=pid, temp_track_id=tid,
                x1=x,y1=10,x2=x+30,y2=110,team="A",provenance="RECOVERED")


class RecoveryTests(unittest.TestCase):
    def test_partial_truth_and_stitched_suffix(self):
        s = score([track(0,"A#7-2"),track(0,"B#5","D3",100)], [ref(0)])
        self.assertEqual(s["exact"],1)
        self.assertNotIn("precision",s)

    def test_distinct_matches(self):
        s = score([track(1)], [ref(1),ref(1,"B#9",5)])
        self.assertEqual((s["matched"],s["missing"],s["unknown"]),(1,1,1))

    def test_geometric_match_before_jersey(self):
        s = score([track(1,"B#9"),track(1,"A#7","D3",100)], [ref(1),ref(1,"B#9",100)])
        self.assertEqual(s["wrong"],2)
        self.assertEqual(s["mean_iou"],1.)

    def test_gap_with_switch_and_reacquisition(self):
        rows = [track(0),track(1,x=100),track(2,"A#7","D2"),track(3,"A#7","D2")]
        s = score(rows,[ref(i) for i in range(4)])
        self.assertEqual((s["fragments"],s["switches"],s["longest_streak"]),(1,1,2))
        self.assertAlmostEqual(s["identity_delay_s"],.1)
        self.assertAlmostEqual(s["recovery_delay_s"],.05)

    def test_missing_labels_do_not_create_switches(self):
        s = score([track(1),track(4,"D2","D2")],[ref(1),ref(4)])
        self.assertEqual((s["intervals"],s["switches"]),(2,0))

    def test_oracle_isolated_from_measured_replay(self):
        sequence, balls, labels, refs, groups = [], [], {}, {}, {}
        for i in range(10):
            sequence.append(([],Observation("clip",i,i*.05,"basketball",None,"missing")))
            balls.append(dict(clip_id="clip",frame_id=i,timestamp_s=i*.05,raw_u=None,raw_v=None,
                              u=None,v=None,accepted=False))
            labels[i] = dict(subject="A#7",team="A",state="CONTROL",u="15",v="46")
            refs[i,"A#7"] = (0,10,30,110)
            groups[i] = [track(i,"A#7")]
        self.assertGreater(_replay("improved","ball",sequence,balls,{},groups,labels,refs,{})["correct_jersey"],0)
        self.assertEqual(_replay("improved","none",sequence,balls,{},groups,labels,refs,{})["confirmed"],0)
        self.assertTrue(all(not b["accepted"] for b in balls))
