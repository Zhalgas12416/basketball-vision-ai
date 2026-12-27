import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.basketball_run import apply_context_reviews, apply_shot_reviews, box_scores, missed_pass_reviews, possession_rows, review_provenance, run


class BasketballRunTests(unittest.TestCase):
    def test_uncertainty_disallows_grace_and_unresolved_actor_in_counted_events(self):
        states = ["PLAYER_CONTROL", "PLAYER_CONTROL", "CONTROL_GRACE", "CONTESTED", "MISSING", "UNASSIGNED", "IN_FLIGHT", "EXCLUDED"]
        timeline = [dict(clip_id="game", frame_id=i, timestamp_s=i*.04, state=s, controller=pid)
                    for i, (s, pid) in enumerate(zip(states, ["A#2", "D2", "A#2", None, None, None, None, None]))]
        players = [dict(clip_id="game", frame_id=i, player_id=pid, persistent_id=stable, temp_track_id="D2", team="A")
                   for i, (pid, stable) in enumerate([("A#2", "A#2"), ("D2", None), ("A#2", "A#2")])]
        ball = [dict(**{k: row[k] for k in ("clip_id", "frame_id", "timestamp_s")},
                     accepted=i != 2, raw_u=12., raw_v=24.) for i, row in enumerate(timeline)]
        result = possession_rows(timeline, players, ball)
        self.assertEqual([row["possession_status"] for row in result],
                         ["CONFIRMED_IDENTITY", "TEMPORARY_IDENTITY", "UNKNOWN", "CONTESTED", "UNKNOWN", "LOOSE_BALL",
                          "POSSIBLE_FLIGHT", "EXCLUDED_NEAR_BALL"])
        self.assertEqual([row["controller"] for row in result], ["A#2", None, None, None, None, None, None, None])
        self.assertIsNone(result[2]["ball_u"])

    def test_oracle_exports_a_pass_make_and_miss_with_traceable_points(self):
        points = [(10, 40), (28, 38), (47, 39), (63, 41),
                  (53, 48), (84, 22), (92, 10), (100, 17), (101, 27), None,
                  (50, 48), (85, 24), (96, 10), (122, 18), (128, 27), None]
        actors = {0: "A#1", 3: "A#2", 4: "A#2", 10: "A#1"}
        timeline, balls, players, oracle = [], [], [], []
        for i, point in enumerate(points):
            frame = dict(clip_id="game", frame_id=i, timestamp_s=i*.04)
            actor = actors.get(i)
            state = "PLAYER_CONTROL" if actor else "IN_FLIGHT" if point else "MISSING"
            u, v = point or (None, None)
            timeline.append(dict(**frame, controller=actor, state=state))
            balls.append(dict(**frame, accepted=bool(point), raw_u=u, raw_v=v))
            if actor:
                players.append(dict(**frame, player_id=actor, persistent_id=actor, temp_track_id=actor, team="A"))
            oracle.append(dict(**frame, controller=actor, controller_team="A" if actor else None, state=state,
                               ball_u=u, ball_v=v, shot_outcome={4: "MADE", 10: "MISSED"}.get(i),
                               point_value=3 if i == 4 else None))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, rows in (("timeline", timeline), ("players", players), ("ball_trajectory", balls)):
                pq.write_table(pa.Table.from_pylist(rows), root/(name+".parquet"))
            reference = root/"oracle.json"
            reference.write_text(json.dumps(oracle), encoding="utf-8")
            hoop = (90, 18, 110, 22)
            run(root, root/"oracle", hoop, reference)
            score = json.loads((root/"oracle"/"box_score.json").read_text())
            events = json.loads((root/"oracle"/"events.json").read_text())
            self.assertEqual([e["status"] for e in events].count("CONFIRMED"), 5)
            self.assertEqual([e["event_type"] for e in events if e["event_type"].startswith("POSSESSION_")],
                             ["POSSESSION_ACQUISITION", "POSSESSION_RELEASE"])
            acquisition, = [e for e in events if e["event_type"] == "POSSESSION_ACQUISITION"]
            self.assertEqual(acquisition["evidence_playback"], {"start_s": .08, "end_s": .16})
            assist, = [e for e in events if e["event_type"] == "ASSIST"]
            self.assertTrue(all(e["evidence"] and e["input_mode"]=="oracle" for e in events))
            self.assertEqual((assist["event_type"], assist["pass_event_id"],
                              assist["shot_event_id"]), ("ASSIST", "E0001", "E0002"))
            self.assertEqual(score["review_event_ids"], [assist["event_id"]])
            item, = json.loads((root/"oracle"/"review_queue.json").read_text())
            self.assertEqual(item["event_id"], assist["event_id"])
            self.assertEqual(item["linked_event_ids"], ["E0002", "E0001"])
            self.assertEqual(item["reason"], "candidate")
            self.assertEqual(item["clip_start_s"], 0)
            self.assertEqual(score["teams"], [dict(team="A", passes=1, passes_received=1, shot_attempts=2,
                                                  made=1, missed=1, points=3, makes_without_point_value=0,
                                                  field_goals_made=1, field_goals_attempted=1,
                                                  three_pointers_made=1, three_pointers_attempted=1,
                                                  free_throws_made=None, free_throws_attempted=None, assists=None,
                                                  offensive_rebounds=None, defensive_rebounds=None,
                                                  turnovers=None, steals=None, blocks=None)])
            run(root, root/"automatic", hoop)
            automatic = json.loads((root/"automatic"/"box_score.json").read_text())
            self.assertEqual(automatic["teams"][0]["points"], 0)
            self.assertEqual([c["event_id"] for c in score["contributions"]
                              if c["stat"] == "points"], ["E0002", "E0002"])
            self.assertTrue(all(v is None for v in score["unavailable_statistics"].values()))
            self.assertFalse(any(c["event_id"] in automatic["review_event_ids"]
                                 for c in automatic["contributions"]))
            with self.assertRaisesRegex(ValueError, "unique"):
                box_scores([events[0], events[0]])
            self.assertEqual(len(automatic["review_event_ids"]), 2)
            players[0]["persistent_id"] = None
            pq.write_table(pa.Table.from_pylist(players), root/"players.parquet")
            run(root, root/"temporary", hoop)
            candidate, = [e for e in json.loads((root/"temporary"/"events.json").read_text())
                          if e["event_type"] == "PASS"]
            self.assertEqual(candidate["status"], "REVIEW")
            self.assertIsNone(candidate["player_id"])
            self.assertEqual(candidate["recipient_id"], "A#2")
            queue = json.loads((root/"temporary"/"review_queue.json").read_text())
            item = next(item for item in queue if item["event_id"] == candidate["event_id"])
            self.assertEqual(item["sender_track_id"], "A#1")
            scores = json.loads((root/"temporary"/"box_score.json").read_text())
            self.assertFalse(any(row["stat"] == "passes" for row in scores["contributions"]))
            players[0]["persistent_id"] = "A#1"
            players[1]["persistent_id"] = players[2]["persistent_id"] = None
            pq.write_table(pa.Table.from_pylist(players), root/"players.parquet")
            run(root, root/"temporary_shot", hoop)
            events = json.loads((root/"temporary_shot"/"events.json").read_text())
            shot, = [e for e in events if e.get("shooter_track_id") == "A#2"]
            self.assertEqual((shot["status"], shot["player_id"], shot["start_frame_id"]), ("REVIEW", None, 4))
            queue = json.loads((root/"temporary_shot"/"review_queue.json").read_text())
            self.assertTrue(any(r.get("shooter_track_id") == "A#2" for r in queue))
            scores = json.loads((root/"temporary_shot"/"box_score.json").read_text())
            self.assertFalse(any(row["stat"] == "shot_attempts" for row in scores["contributions"]))



    def test_review_provenance_credits_team_statistics_once(self):
        events = [
            dict(event_id="auto", input_mode="automatic", status="REVIEW",
                 event_type="SHOT_ATTEMPT", player_id=None, team="A"),
            dict(event_id="reviewed", input_mode="reviewed", status="CONFIRMED",
                 event_type="PASS", player_id="A#7", recipient_id="A#8", team="A"),
        ]
        modes = review_provenance(events, box_scores(events))
        self.assertEqual(modes["automatic"], dict(event_status={"REVIEW": 1}, team_stat_credit={}))
        self.assertEqual(modes["reviewed"], dict(event_status={"CONFIRMED": 1},
                                                team_stat_credit={"passes": 1, "passes_received": 1}))

    def test_reviewed_pass_can_credit_only_verified_actor(self):
        timeline = [dict(frame_id=i, timestamp_s=i/10) for i in range(10)]
        review = dict(event_type="PASS", start_frame_id=2, end_frame_id=7, team="B",
                      player_id="B#13", source="review fixture", evidence_frames=[2, 4, 7])
        event, = missed_pass_reviews([], timeline, [review])
        event["event_id"] = "E0001"
        scores = box_scores([event])
        self.assertEqual(scores["teams"][0]["passes"], 1)
        self.assertEqual(scores["teams"][0]["passes_received"], 1)
        self.assertEqual([(p["player_id"], p["passes"]) for p in scores["players"]], [("B#13", 1)])
        self.assertEqual(scores["unattributed_event_ids"], ["E0001"])
        with self.assertRaisesRegex(ValueError, "cannot overlap"):
            list(missed_pass_reviews([event], timeline, [review]))
        with self.assertRaisesRegex(ValueError, "Invalid reviewed pass"):
            list(missed_pass_reviews([], timeline, [dict(review, recipient_id="A#7")]))

    def test_review_can_add_a_missed_automatic_shot_once(self):
        rows = [dict(frame_id=i, timestamp_s=i/10) for i in range(10)]
        review = dict(candidate_start_frame_id=None, start_frame_id=2, end_frame_id=7, team="B",
                      player_id="B#13", outcome="MADE", point_value=1, source="review fixture",
                      evidence_frames=[2, 4, 7])
        events = []
        with self.assertRaisesRegex(ValueError, "internal evidence"):
            apply_shot_reviews(events, rows, [dict(review, evidence_frames=[2, 7])])
        apply_shot_reviews(events, rows, [review])
        self.assertEqual(events[0]["evidence"][1]["frame_id"], 4)
        events[0]["event_id"] = "E0001"
        score = box_scores(events)
        self.assertEqual(score["players"][0]["free_throws_made"], 1)
        self.assertEqual(score["teams"][0]["points"], 1)
        with self.assertRaisesRegex(ValueError, "overlapping shot"):
            apply_shot_reviews(events, rows, [review])

    def test_review_confirms_team_attempt_without_fabricating_player(self):
        rows = [dict(frame_id=i, timestamp_s=i*.04) for i in range(10)]
        event = dict(event_id="E0001", event_type="SHOT_ATTEMPT", status="REVIEW", outcome="UNKNOWN",
                     start_frame_id=3, end_frame_id=6, player_id=None, team=None, evidence=[])
        review = dict(candidate_start_frame_id=3, start_frame_id=1, end_frame_id=7,
                      team="B", outcome="MISSED", source="review fixture", evidence_frames=[1, 6, 7])
        for invalid in (dict(review, end_frame_id=5), dict(review, point_value=2),
                        dict(review, player_id="A#2"), dict(review, evidence_frames=[1, 7, 99])):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                apply_shot_reviews([dict(event)], rows, [invalid])
        self.assertEqual(box_scores([event])["review_event_ids"], ["E0001"])
        apply_shot_reviews([event], rows, [review])
        score = box_scores([event])
        self.assertEqual(score["players"], [])
        self.assertEqual(score["teams"][0]["shot_attempts"], 1)
        self.assertEqual(score["teams"][0]["missed"], 1)
        self.assertIsNone(score["teams"][0]["field_goals_attempted"])
        typed = box_scores([dict(event, shot_value=1)])
        self.assertEqual(typed["teams"][0]["free_throws_attempted"], 1)
        self.assertEqual(typed["teams"][0]["free_throws_made"], 0)
        self.assertEqual(score["unattributed_event_ids"], ["E0001"])
        self.assertEqual([r["frame_id"] for r in event["evidence"]], [1, 6, 7])

    def test_context_reviews_keep_provenance_and_credit_only_confirmed_candidates(self):
        event = dict(event_id="E2", event_type="REBOUND", team="B", player_id="B#2",
                     status="REVIEW", outcome="DEFENSIVE", start_frame_id=1, end_frame_id=2, evidence=[])
        rows = [dict(frame_id=i, timestamp_s=i*.04) for i in (1, 2)]
        review = dict(event_id="E2", event_type="REBOUND", source="scorer", decision="CONFIRMED", evidence_frames=[1, 2])
        with self.assertRaises(ValueError):
            apply_context_reviews([event], rows, [dict(review, evidence_frames=[2])])
        rejected = dict(event, evidence=[])
        apply_context_reviews([rejected], rows, [dict(review, decision="REJECTED")])
        self.assertEqual(box_scores([rejected])["contributions"], [])
        apply_context_reviews([event], rows, [review])
        result = box_scores([event])
        self.assertEqual(result["players"][0]["defensive_rebounds"], 1)
        self.assertEqual(result["teams"][0]["defensive_rebounds"], 1)
        self.assertTrue(all(c["event_id"] == "E2" for c in result["contributions"]))

    def test_steal_requires_explicit_credit_on_reviewed_turnover(self):
        candidate = dict(event_id="E1", event_type="TURNOVER", status="REVIEW", team="A",
                         player_id="A#1", recipient_team="B", recipient_id="B#2",
                         start_frame_id=1, end_frame_id=2, evidence=[])
        rows = [dict(frame_id=i, timestamp_s=i*.04) for i in (1, 2)]
        for credit in (False, True):
            event = dict(candidate, evidence=[])
            apply_context_reviews([event], rows, [dict(event_id="E1", event_type="TURNOVER",
                decision="CONFIRMED", source="scorer", evidence_frames=[1, 2], credit_steal=credit)])
            teams = {r["team"]: r for r in box_scores([event])["teams"]}
            self.assertEqual(teams["A"]["turnovers"], 1)
            self.assertEqual(teams.get("B", {}).get("steals"), 1 if credit else None)

    def test_reviewed_block_credits_opponent_without_changing_shot(self):
        event = dict(event_id="E1", event_type="SHOT_ATTEMPT", status="REVIEW", outcome="UNKNOWN",
                     start_frame_id=1, end_frame_id=2, player_id=None, team=None, evidence=[])
        rows = [dict(frame_id=i, timestamp_s=i*.04) for i in (1, 2)]
        review = dict(candidate_start_frame_id=1, start_frame_id=1, end_frame_id=2, team="B",
                      outcome="MISSED", source="scorer", evidence_frames=[1, 2], blocker_id="A#5", block_frame_id=1)
        for invalid in (dict(review, blocker_id="B#5"), dict(review, block_frame_id=0),
                        dict(review, outcome="MADE")):
            with self.assertRaises(ValueError):
                apply_shot_reviews([event], rows, [invalid])
        apply_shot_reviews([event], rows, [review])
        result = box_scores([event])
        teams = {r["team"]: r for r in result["teams"]}
        self.assertEqual((teams["A"]["blocks"], teams["B"]["missed"]), (1, 1))
        self.assertEqual(result["players"][0]["player_id"], "A#5")
        self.assertEqual(result["unattributed_event_ids"], ["E1"])
