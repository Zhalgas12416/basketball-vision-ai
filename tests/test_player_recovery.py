import unittest

import numpy as np

from adapters.player_recovery import recover
from adapters.player_proposals import person_boxes, suppress
from identification.recovery_identity import bridge_short_gaps, resolve


def sample(i, pid="T", digit="8"):
    texture = np.zeros((24,20),np.uint8)
    texture[6:12] = 200
    texture[:, i%5*4:i%5*4+4] = 150
    return dict(frame_id=i, timestamp_s=i*.06, clip_id="test", x1=20, y1=10, x2=50, y2=110,
                player_id=pid, prior_id=pid,temp_track_id=pid, team="A", prior_team="A",
                number_read=digit, read_score=.91, signature=texture.tobytes(),
                provenance="DETECTED")


class PlayerRecoveryTests(unittest.TestCase):
    def test_offline_bridge_combines_independent_votes_without_rewriting_live_ids(self):
        rng = np.random.default_rng(34)
        rows = [sample(i) for i in (0, 1, 2, 6, 7, 8)]
        for row in rows:
            row["signature"] = rng.integers(0, 256, (24, 20), dtype=np.uint8).tobytes()
        baseline = [dict(row) for row in rows]
        resolve(baseline)
        _, _, bridged = bridge_short_gaps(rows)
        self.assertEqual(bridged, [{"temp_track_id": "T", "offline_rows_added": 6}])
        self.assertEqual([row["live_id"] for row in rows], [row["live_id"] for row in baseline])
        self.assertTrue(all(row["player_id"] == "A#8" for row in rows))

    def test_offline_bridge_withholds_conflicts_and_competing_tracks(self):
        for competitor in (False, True):
            rng = np.random.default_rng(34)
            rows = [sample(i, digit="8" if competitor or i < 6 else "7") for i in (0, 1, 2, 6, 7, 8)]
            if competitor:
                rows.append(sample(4, pid="R", digit=None))
                rows.sort(key=lambda row: row["frame_id"])
            for row in rows:
                row["signature"] = rng.integers(0, 256, (24, 20), dtype=np.uint8).tobytes()
            _, _, bridged = bridge_short_gaps(rows)
            self.assertEqual(bridged, [])
            self.assertTrue(all(row["player_id"] == row["temp_track_id"] for row in rows))
    def test_guarded_readers_require_an_extra_vote_for_dark_single_digits(self):
        for digits, methods, expected in (
            ("1", ["dark"] * 4, "T"),
            ("1", ["light"] * 3 + ["dark"], "T"),
            ("1", ["dark"] * 5, "A#1"),
            ("4", ["light"] * 4, "A#4"),
            ("15", ["dark"] * 4, "A#15"),
        ):
            with self.subTest(digits=digits, methods=methods):
                rows = [dict(sample(i, digit=digits), reader_method=method) for i, method in enumerate(methods)]
                resolve(rows, guarded_readers=True)
                self.assertEqual(rows[-1]["live_id"], expected)
                self.assertTrue(all(row["player_id"] == expected for row in rows))

    def test_guarded_bridge_uses_the_same_single_digit_requirement(self):
        for method, expected in (("dark", "T"), ("light", "A#8")):
            with self.subTest(method=method):
                rng = np.random.default_rng(34)
                rows = [dict(sample(i), reader_method=method) for i in (0, 1, 6, 7)]
                for row in rows:
                    row["signature"] = rng.integers(0, 256, (24, 20), dtype=np.uint8).tobytes()
                bridge_short_gaps(rows, guarded_readers=True)
                self.assertTrue(all(row["player_id"] == expected for row in rows))
                self.assertTrue(all(row["live_id"] == "T" for row in rows))

    def test_guarded_offline_identity_withholds_a_single_digit_after_repeated_full_reads(self):
        for pair, count, veto in (("11", 2, True), ("11", 1, False), ("12", 0, False), ("34", 2, False)):
            with self.subTest(pair=pair, count=count):
                rng = np.random.default_rng(47)
                rows = [dict(sample(i, digit="1" if i < 5 else pair if i < 5 + count else None),
                             reader_method="light") for i in range(8)]
                for row in rows:
                    row["signature"] = rng.integers(0, 256, (24, 20), dtype=np.uint8).tobytes()
                original = [dict(row) for row in rows]
                resolve(original)
                audit, _ = resolve(rows, guarded_readers=True)
                self.assertEqual([r["live_id"] for r in rows], [r["live_id"] for r in original])
                self.assertEqual([r["player_id"] for r in rows], ["T" if veto else "A#1"] * 8)
                self.assertEqual(audit[0]["evidence"], "partial_number_conflict" if veto else "supported")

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

    def test_independent_contradiction_withholds_identity_until_motion_split(self):
        rng = np.random.default_rng(7)
        rows = [sample(i, digit="8" if i < 10 else "7") for i in range(18)]
        for i, row in enumerate(rows):
            row["signature"] = rng.integers(0, 256, (24, 20), dtype=np.uint8).tobytes()
            row["read_score"] = .98 if i < 10 else .86
            if i >= 14:
                row.update(x1=200, x2=230)

        audit, _ = resolve(rows)

        self.assertTrue(all(r["vote"] for r in rows))
        self.assertEqual(rows[12]["live_id"], "A#8")
        self.assertEqual(rows[13]["live_id"], "T")
        self.assertTrue(all(r["player_id"] == "T" for r in rows[:14]))
        self.assertEqual(audit[0]["evidence"], "conflict")
        self.assertEqual(audit[0]["candidates"], ["A#7", "A#8"])
        self.assertEqual(rows[-1]["live_id"], "A#7")
        self.assertTrue(all(r["player_id"] == "A#7" for r in rows[14:]))

    def test_conflicting_confirmation_after_old_reads_expire_cannot_flip_live_id(self):
        rng = np.random.default_rng(8)
        rows = [sample(i, digit="8" if i < 4 else "7" if i >= 30 else None)
                for i in range(34)]
        for row in rows:
            row["signature"] = rng.integers(0, 256, (24, 20), dtype=np.uint8).tobytes()

        audit, _ = resolve(rows)

        self.assertEqual(rows[3]["live_id"], "A#8")
        self.assertTrue(all(r["live_id"] == "T" for r in rows[30:]))
        self.assertTrue(all(r["player_id"] == "T" for r in rows))
        self.assertEqual(audit[0]["candidates"], ["A#7", "A#8"])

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
