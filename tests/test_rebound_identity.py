import unittest
from collections import defaultdict

from events.rebound_identity import rebound_identity, rebound_identity_window


class ReboundIdentityTests(unittest.TestCase):
    def test_requires_a_continuous_track_and_rejects_identity_conflicts(self):
        rows = [dict(frame_id=i, timestamp_s=i/30, temp_track_id="D68", team="B", segment=0,
                     x1=100, y1=100, x2=140, y2=210, persistent_id=None) for i in range(18)]
        rebound = dict(end_frame_id=17, end_timestamp_s=17/30, team="B", temporary_track_id="D68")
        votes = [dict(frame_id=i, timestamp_s=i/30, digit="2", score=.83, margin=.09) for i in (0, 3, 6, 9)]
        by_frame = defaultdict(list, {row["frame_id"]: [row] for row in rows})
        self.assertEqual(rebound_identity(rebound_identity_window(rows, rebound), votes, by_frame, rebound), "B#2")

        gap = rows[:10] + rows[14:]
        self.assertEqual(rebound_identity_window(gap, rebound), rows[14:])
        self.assertIsNone(rebound_identity(rebound_identity_window(gap, rebound), votes, by_frame, rebound))
        switched = [*rows[:10], dict(rows[10], team="A"), *rows[11:]]
        self.assertEqual(rebound_identity_window(switched, rebound), rows[11:])

        by_frame[17].append(dict(temp_track_id="other", persistent_id="B#2"))
        self.assertIsNone(rebound_identity(rows, votes, by_frame, rebound))
