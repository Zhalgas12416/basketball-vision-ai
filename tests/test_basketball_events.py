import unittest

from events.basketball_events import (
    possession_transitions, recognize_events, review_sparse_rim_crossings, review_temporary_events,
)


def sample(i, ball, controller=None, state=None, **extra):
    u, v = ball or (None, None)
    return dict(frame_id=100+i, timestamp_s=10+i*.04, controller=controller,
                controller_team=controller.split("#")[0] if controller else None, ball_u=u, ball_v=v,
                state=state or ("PLAYER_CONTROL" if controller else "IN_FLIGHT"), **extra)


class BasketballEventsTests(unittest.TestCase):
    def test_possession_boundaries_require_observed_stable_control(self):
        frames = [sample(0, (10, 40)), sample(1, (20, 40), "A#1"),
                  sample(2, (30, 40), "A#1"), sample(3, (40, 40))]
        acquired, released = possession_transitions(frames)
        self.assertEqual((acquired["event_type"], acquired["start_frame_id"], acquired["player_id"]),
                         ("POSSESSION_ACQUISITION", 101, "A#1"))
        self.assertEqual((released["event_type"], released["start_frame_id"], released["player_id"]),
                         ("POSSESSION_RELEASE", 102, "A#1"))
        for replacement in (sample(2, None, "A#1"), sample(2, (30, 40), state="CONTESTED"),
                            sample(2, (30, 40), "A#2")):
            self.assertEqual(list(possession_transitions([*frames[:2], replacement, frames[3]])), [])
        self.assertEqual(list(possession_transitions([*frames[:3], sample(9, (40, 40))])), [acquired])

    def test_observed_teammate_transfer_confirms_pass(self):
        frames = [sample(0, (10, 40), "A#1"), sample(1, (28, 38)),
                  sample(2, (47, 39)), sample(3, (63, 41), "A#2")]
        event, = recognize_events(frames)
        self.assertEqual((event["event_type"], event["status"]), ("PASS", "CONFIRMED"))
        self.assertEqual((event["player_id"], event["recipient_id"]), ("A#1", "A#2"))
        self.assertEqual([r["frame_id"] for r in event["evidence"]], [100, 101, 102, 103])

    def test_temporary_transfer_is_reviewable_without_player_attribution(self):
        first = dict(sample(0, (10, 40), state="PLAYER_CONTROL", possession_status="TEMPORARY_IDENTITY",
                            temporary_track_id="D1"), controller_team="A")
        last = sample(3, (63, 41), "A#2", temporary_track_id="D2")
        frames = [first, sample(1, (28, 38)), sample(2, (47, 39)), last]
        candidate, = review_temporary_events(frames)
        self.assertEqual((candidate["event_type"], candidate["status"]), ("PASS", "REVIEW"))
        self.assertEqual((candidate["player_id"], candidate["recipient_id"]), (None, "A#2"))
        self.assertEqual((candidate["sender_track_id"], candidate["recipient_track_id"]), ("D1", "D2"))
        self.assertEqual(list(recognize_events(frames)), [])
        self.assertEqual(list(review_temporary_events([*frames[:-1], dict(last, temporary_track_id="D1")])), [])
        self.assertEqual(list(review_temporary_events([first, sample(1, None), *frames[2:]])), [])
        self.assertEqual(list(review_temporary_events([*frames[:-1], dict(last, controller_team="B")])), [])

    def test_shot_from_temporary_track_keeps_release_without_credit(self):
        release = dict(sample(0, (53, 48), state="PLAYER_CONTROL", temporary_track_id="D1",
                              possession_status="TEMPORARY_IDENTITY", shot_outcome="MADE", point_value=3),
                       controller_team="A")
        frames = [release, sample(1, (84, 22)), sample(2, (92, 10)),
                  sample(3, (100, 17)), sample(4, (101, 27))]
        shot, = review_temporary_events(frames, (90, 18, 110, 22))
        self.assertEqual((shot["event_type"], shot["status"], shot["outcome"]), ("SHOT_ATTEMPT", "REVIEW", "MADE"))
        self.assertEqual((shot["shooter_track_id"], shot["player_id"], shot["points"]), ("D1", None, None))
        self.assertEqual(shot["evidence"][0]["kind"], "release")

    def test_sparse_rim_review_requires_observed_descent_on_both_sides(self):
        hoop = (90, 38, 110, 42)
        frames = [sample(0, (92, 15)), sample(1, (97, 25)), sample(2, None, state="MISSING"),
                  sample(6, (100, 47)), sample(7, (101, 53))]
        candidate, = review_sparse_rim_crossings(frames, hoop, [])
        self.assertEqual((candidate["event_type"], candidate["status"], candidate["outcome"]),
                         ("SHOT_ATTEMPT", "REVIEW", "UNKNOWN"))
        self.assertEqual([e["frame_id"] for e in candidate["evidence"]], [100, 101, 106, 107])
        self.assertEqual(list(review_sparse_rim_crossings(frames, hoop, [candidate])), [])
        for invalid in ([*frames[:2], sample(2, None, state="CONTESTED"), *frames[3:]],
                        [*frames[:3], sample(12, (100, 47)), sample(13, (101, 53))],
                        [*frames[:-1], sample(7, (101, 46))],
                        [sample(0, (92, 24)), *frames[1:]]):
            self.assertEqual(list(review_sparse_rim_crossings(invalid, hoop, [])), [])

    def test_short_rim_crossing_needs_opt_in_observed_recovery(self):
        hoop = (90, 38, 110, 42)
        frames = [sample(0, (92, 26)), sample(1, (97, 35), ball_source="rim_foreground"),
                  sample(2, None, state="MISSING"), sample(3, (100, 43)), sample(4, (101, 49))]
        self.assertEqual(list(review_sparse_rim_crossings(frames, hoop, [])), [])
        candidate, = review_sparse_rim_crossings(frames, hoop, [], include_recovered=True)
        self.assertEqual((candidate["status"], candidate["outcome"], candidate["points"]),
                         ("REVIEW", "UNKNOWN", None))
        del frames[1]["ball_source"]
        self.assertEqual(list(review_sparse_rim_crossings(frames, hoop, [], include_recovered=True)), [])

    def test_missing_contested_and_opponent_transfers_are_not_passes(self):
        release = sample(0, (10, 40), "A#1")
        receive = sample(3, (63, 41), "A#2")
        for middle, end in (
            ([sample(1, None), sample(2, (49, 38))], receive),
            ([sample(1, (29, 38), state="CONTESTED"), sample(2, (49, 38))], receive),
            ([sample(1, (29, 38)), sample(2, (49, 38))], sample(3, (63, 41), "B#2")),
        ):
            with self.subTest(middle=middle, end=end):
                events = list(recognize_events([release, *middle, end]))
                self.assertEqual([e["event_type"] for e in events],
                                 ["TURNOVER"] if end["controller_team"] == "B" else [])
                self.assertTrue(all(e["status"] == "REVIEW" for e in events))

    def test_lateral_transfer_in_front_of_rim_preserves_verified_receipt(self):
        hoop = (90, 38, 110, 42)
        frames = [sample(0, (200, 65), "A#1"), sample(1, (150, 33)),
                  sample(2, (104, 20)), sample(3, (65, 27)),
                  sample(4, (20, 47)), sample(5, (10, 55), "A#2")]
        event, = recognize_events(frames, hoop)
        self.assertEqual((event["event_type"], event["recipient_id"]), ("PASS", "A#2"))
        opponent, = recognize_events([*frames[:-1], sample(5, (10, 55), "B#2")], hoop)
        self.assertEqual((opponent["event_type"], opponent["outcome"]), ("SHOT_ATTEMPT", "UNKNOWN"))
        rim_crossing = [frames[0], sample(1, (160, 30)), sample(2, (115, 22)),
                        sample(3, (100, 35)), sample(4, (95, 46)), frames[-1]]
        shot, = recognize_events(rim_crossing, hoop)
        self.assertEqual((shot["event_type"], shot["outcome"]), ("SHOT_ATTEMPT", "MADE"))

    def test_rim_crossing_is_review_unless_corroborated_by_oracle(self):
        flight = [sample(1, (84, 22)), sample(2, (92, 10)), sample(3, (100, 17)),
                  sample(4, (101, 27)), sample(5, None, state="MISSING")]
        for evidence, status, points in (
            ({}, "REVIEW", None),
            ({"shot_outcome": "MADE", "point_value": 3}, "CONFIRMED", 3),
            ({"shot_outcome": "MADE"}, "CONFIRMED", None),
            ({"shot_outcome": "MISSED", "point_value": 2}, "REVIEW", None),
        ):
            with self.subTest(evidence=evidence):
                event, = recognize_events([sample(0, (53, 48), "A#7", **evidence), *flight],
                                          hoop=(90, 18, 110, 22))
                self.assertEqual((event["event_type"], event["status"], event["outcome"], event["points"]),
                                 ("SHOT_ATTEMPT", status, "MADE", points))
                self.assertEqual(event["end_frame_id"], 104)

    def test_miss_and_unknown_shots_do_not_become_confirmed_points(self):
        release = sample(0, (50, 48), "A#7")
        approach = [sample(1, (85, 24)), sample(2, (96, 10))]
        for flight, outcome in (([sample(3, (122, 18)), sample(4, (128, 27))], "MISSED"),
                                ([sample(3, None, state="MISSING")], "UNKNOWN")):
            with self.subTest(outcome=outcome):
                event, = recognize_events([release, *approach, *flight], hoop=(90, 18, 110, 22))
                self.assertEqual((event["status"], event["outcome"], event["points"]), ("REVIEW", outcome, None))

    def test_late_receiver_does_not_bridge_timestamp_gap(self):
        frames = [sample(0, (10, 40), "A#1"), sample(1, (29, 38)),
                  sample(2, (49, 38)), sample(10, (63, 41), "A#2")]
        self.assertEqual(list(recognize_events(frames)), [])

    def test_pending_receipt_only_preserves_already_observed_flight(self):
        first = sample(0, (10, 40), "A#1")
        pending = sample(3, (59, 41), state="PENDING")
        last = sample(4, (63, 41), "A#2")
        flight = [sample(1, (28, 38)), sample(2, (47, 39))]
        event, = recognize_events([first, *flight, pending, last])
        self.assertEqual(event["evidence"][-2]["kind"], "receipt_pending")
        self.assertEqual(list(recognize_events([first, pending, last])), [])

    def test_rebound_requires_confirmed_miss_and_observed_recovery(self):
        from events.basketball_events import review_rebounds
        shot = dict(event_type="SHOT_ATTEMPT", status="CONFIRMED", outcome="MISSED", team="A",
                    start_frame_id=99, end_frame_id=100)
        frames = [sample(0, (50, 25)), sample(1, (58, 35)), sample(2, (60, 45), "B#2")]
        event, = review_rebounds(frames, [shot])
        self.assertEqual((event["status"], event["player_id"], event["outcome"]), ("REVIEW", "B#2", "DEFENSIVE"))
        for other in (dict(shot, status="REVIEW"), dict(shot, outcome="MADE")):
            self.assertEqual(list(review_rebounds(frames, [other])), [])
        for state, ball in (("CONTESTED", (58, 35)), ("IN_FLIGHT", None)):
            interrupted = [frames[0], sample(1, ball, state=state), frames[-1]]
            self.assertEqual(list(review_rebounds(interrupted, [shot])), [])

    def test_assist_withholds_interrupted_control_and_unconfirmed_make(self):
        from events.basketball_events import review_assists
        frames = [sample(i, (60, 35), "A#2") for i in range(3)]
        transfer = dict(event_type="PASS", event_id="E1", status="CONFIRMED", player_id="A#1",
                        recipient_id="A#2", team="A", start_frame_id=97, timestamp_s=9.88,
                        end_frame_id=100, end_timestamp_s=10.)
        shot = dict(event_type="SHOT_ATTEMPT", event_id="E2", status="CONFIRMED", outcome="MADE",
                    player_id="A#2", team="A", start_frame_id=102, timestamp_s=10.08,
                    end_frame_id=108, end_timestamp_s=10.32)
        self.assertEqual(len(list(review_assists(frames, [transfer, shot]))), 1)
        for state in ("CONTESTED", "MISSING"):
            self.assertEqual(list(review_assists([frames[0], dict(frames[1], state=state), frames[2]],
                                                 [transfer, shot])), [])
        self.assertEqual(list(review_assists(frames, [transfer, dict(shot, status="REVIEW")])), [])
