import unittest

from events.rim_exit import outside_exit, rebound_after_exit


class RimExitTests(unittest.TestCase):
    def test_observed_outside_descent_and_center_crossing(self):
        projection = {i: dict(rim=(50., 40., 100., 60.), anchor_id="court") for i in range(6)}
        event = dict(timestamp_s=.06, end_timestamp_s=.18, end_frame_id=3)
        balls = {i: dict(timestamp_s=i*.06, accepted=True, raw_u=118., raw_v=y)
                 for i, y in enumerate((28., 39., 49., 55., 70., 85.))}
        support = outside_exit(event, projection, balls, {})
        self.assertEqual([row["frame_id"] for row in support], [1, 2, 3, 4, 5])

        balls[2].update(raw_u=80.)
        balls[3].update(raw_u=82.)
        self.assertEqual(outside_exit(event, projection, balls, {}), [])
        balls[2].update(raw_u=118.)
        balls[3].update(raw_u=118.)
        projection[3].update(anchor_id="other")
        self.assertEqual(outside_exit(event, projection, balls, {}), [])

    def test_native_gap_controls_can_create_a_temporary_review_rebound(self):
        shot = dict(start_frame_id=12, team=None)
        end = dict(kind="outside_rim_observation", frame_id=17, timestamp_s=0., ball_u=10., ball_v=10.)
        balls, roles, analytics = [], {}, {}
        for i in range(8):
            fid = 17+i
            balls.append(dict(clip_id="game", frame_id=fid, timestamp_s=i*.033, accepted=i != 3,
                              raw_u=10. if i < 2 else 150., raw_v=10. if i < 2 else 136.))
            roles[fid] = [dict(temp_track_id="P1", team="B", original_source="sam", box=(125., 100., 175., 200.))]
            analytics[fid, "P1"] = dict(persistent_id=None)
        gap = dict(frame_id=20, timestamp_s=.099, raw_u=150., raw_v=136., foreground_score=13.,
                   before_frame_id=19, after_frame_id=21)
        self.assertIsNone(rebound_after_exit(shot, end, balls, [], roles, analytics))
        result = rebound_after_exit(shot, end, balls, [gap], roles, analytics)
        self.assertEqual((result["end_frame_id"], result["temporary_track_id"], result["status"]), (23, "P1", "REVIEW"))
        self.assertIsNone(result["outcome"])
        self.assertIsNone(result["player_id"])

        roles[21].append(dict(temp_track_id="R1", team="NONPLAYER", original_source="sam",
                              box=(126., 99., 176., 200.)))
        self.assertIsNone(rebound_after_exit(shot, end, balls, [gap], roles, analytics))
