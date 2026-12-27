import unittest

from scripts.identity_merge import reconcile


def row(frame, track, identity=None, box=(12, 20, 52, 120), vote=False):
    return dict(clip_id="clip", frame_id=frame, timestamp_s=frame/30., temp_track_id=track,
                team="B", box=box, player_id=identity or track, live_id=track,
                number_read="13", vote=vote, identity_confidence=None)


class CrossWindowIdentityTests(unittest.TestCase):
    def inputs(self):
        earlier = [row(i, "first") for i in range(1, 5)]
        returning = [row(i, "second") for i in range(40, 48)]
        primary = earlier + returning
        dense = [dict(r, player_id="B#13" if r["temp_track_id"] == "first" else r["player_id"]) for r in primary]
        later = [row(i, "extension", "B#13", vote=i % 2 == 0) for i in range(44, 54)]
        return primary, dense, later

    def test_overlap_and_later_votes_append_offline_ids(self):
        primary, dense, later = self.inputs()
        changes = reconcile(primary, dense, later)
        self.assertEqual(len(changes), 12)
        self.assertEqual({r["player_id"] for r in primary}, {"B#13"})
        self.assertTrue(all(r["live_id"] == r["temp_track_id"] for r in primary))

    def test_competing_boxes_and_missing_later_evidence_prevent_link(self):
        for conflict in ("overlap", "votes", "existing_id", "covered_frames", "alias"):
            with self.subTest(conflict=conflict):
                primary, dense, later = self.inputs()
                if conflict == "overlap":
                    later.append(row(45, "competitor"))
                elif conflict == "votes":
                    later = [dict(r, vote=r["frame_id"] <= 47) for r in later]
                elif conflict == "existing_id":
                    primary[0]["live_id"] = "B#13"
                elif conflict == "alias":
                    later[0]["player_id"] = "B#13-2"
                else:
                    primary.append(row(48, "second"))
                    dense.append(dict(primary[-1]))
                    later = [r for r in later if r["frame_id"] != 48]
                self.assertEqual(reconcile(primary, dense, later), [])
