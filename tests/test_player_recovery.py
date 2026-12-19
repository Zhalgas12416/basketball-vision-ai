import unittest

import numpy as np

from adapters.player_recovery import recover
from adapters.player_proposals import person_boxes, suppress
from identification.recovery_identity import resolve


def sample(i, pid="T", digit="8"):
    texture = np.zeros((24,20),np.uint8)
    texture[6:12] = 200
    texture[:, i%5*4:i%5*4+4] = 150
    return dict(frame_id=i, timestamp_s=i*.06, clip_id="test", x1=20, y1=10, x2=50, y2=110,
                player_id=pid, prior_id=pid,temp_track_id=pid, team="A", prior_team="A",
                number_read=digit, read_score=.91, signature=texture.tobytes(),
                provenance="DETECTED")


class PlayerRecoveryTests(unittest.TestCase):
    def test_no_vote_for_repeated_texture(self):
        rows = [sample(i) for i in range(8)]
        for row in rows:
            row["signature"] = rows[0]["signature"]
        resolve(rows)
        self.assertEqual(sum(r["vote"] for r in rows),1)
        self.assertTrue(all(r["player_id"]=="T" for r in rows))

    def test_early_error_and_retrospective_confirmation(self):
        rows = [sample(i) for i in range(5)]
        rows[0]["number_read"] = "7"
        resolve(rows)
        self.assertEqual(rows[0]["live_id"],"T")
        self.assertEqual(rows[-1]["live_id"],"A#8")
        self.assertTrue(all(r["player_id"]=="A#8" for r in rows))

    def test_simultaneous_claims_withheld(self):
        rows = [sample(i,k) for i in range(5) for k in ("X","Y")]
        resolve(rows)
        self.assertTrue(all(r["player_id"]==r["temp_track_id"] for r in rows))
        self.assertTrue(all(r["live_id"]==r["temp_track_id"] for r in rows))

    def test_propagation_cannot_teach_ocr(self):
        rows = [dict(sample(i),provenance="PROPAGATED") for i in range(5)]
        resolve(rows)
        self.assertFalse(any(r["vote"] for r in rows))

    def test_recovery_needs_anchor_and_expires(self):
        tracks = {}
        def run(i,base):
            frame = dict(frame_id=i,timestamp_s=i*.06)
            return recover(tracks,frame,base,[],[[21,11,51,111,.8]],None,None,None,"regional",[])
        self.assertFalse(run(0,[]))
        for i in (1,2,3):
            self.assertEqual(len(run(i,[sample(i)])),1)
        self.assertEqual(run(4,[])[0]["provenance"],"RECOVERED")
        self.assertFalse(run(19,[]))

    def test_role_change_stops_recovery(self):
        tracks = {}
        for i in range(4):
            recover(tracks,sample(i),[sample(i)],[],[],None,None,None,"regional",[])
        frame = dict(sample(4),excluded={"T"})
        result = recover(tracks,frame,[],[],[[20,10,50,110,.9]],None,None,None,"regional",[])
        self.assertFalse(result)
        self.assertFalse(tracks)

    def test_unreadable_jerseys(self):
        rows = [sample(i) for i in range(5)]
        for i,r in enumerate(rows):
            r["signature"] = bytes([i*20])*480
        resolve(rows)
        self.assertFalse(any(r["vote"] for r in rows))

    def test_raw_proposals_and_duplicate_suppression(self):
        raw = np.zeros((1,8400,85),np.float32)
        raw[0,0,4:6] = [.8,.9]
        boxes = person_boxes(raw,(640,640),(640,640))
        self.assertEqual(boxes.shape,(1,5))
        self.assertAlmostEqual(boxes[0,4],.72,places=5)
        self.assertEqual(len(suppress(np.vstack([boxes,boxes]))),1)
