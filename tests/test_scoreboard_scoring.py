import unittest

from adapters.scoreboard import score_updates
from events.scoreboard_scoring import corroborate_shots


def reading(i, a, b=0):
    return dict(frame_id=i*8, timestamp_s=i*.25, score=None if a is None else {"A": a, "B": b})


def shot(end=1., team=None, player=None):
    return dict(event_type="SHOT_ATTEMPT", status="REVIEW", end_timestamp_s=end, team=team,
                player_id=player, outcome="UNKNOWN", points=None, evidence=[dict(kind="near_rim")])


class ScoreboardTests(unittest.TestCase):
    def test_stable_increases_ignore_transient_digits_and_reset_without_credit(self):
        values = (0, 0, 0, 8, 0, 2, 2, 2, 8, 8, 8, 9, 9, 9)
        first, second = score_updates(reading(i, number) for i, number in enumerate(values))
        self.assertEqual((first["frame_id"], first["points"], first["before"]["frame_id"]), (40, 2, 32))
        self.assertEqual((second["frame_id"], second["points"]), (88, 1))

    def test_an_unreadable_period_cannot_be_used_as_continuous_evidence(self):
        values = (0, 0, 0, None, None, None, None, 2, 2, 2)
        self.assertEqual(list(score_updates(reading(i, number) for i, number in enumerate(values))), [])

    def test_scoreboard_credits_team_and_keeps_shooter_unattributed(self):
        update = dict(kind="scoreboard_increase", timestamp_s=3., team="A", points=3)
        events = [shot(team="A", player="A#4")]
        corroborate_shots(events, [update])
        event, = events
        self.assertEqual((event["status"], event["outcome"], event["points"]), ("CONFIRMED", "MADE", 3))
        self.assertEqual((event["team"], event["player_id"], event["shooter_candidate_id"]), ("A", None, "A#4"))
        self.assertEqual(event["evidence"][-1], update)

    def test_ambiguous_or_incompatible_scores_do_not_confirm(self):
        update = dict(kind="scoreboard_increase", timestamp_s=3., team="A", points=3)
        for events, updates in (
            ([shot(), shot(end=2.)], [update]),
            ([shot()], [update, dict(update, timestamp_s=4.)]),
            ([shot(team="B")], [update]),
            ([dict(shot(), evidence=[dict(kind="release")])], [update]),
            ([shot(end=4.)], [update]),
        ):
            with self.subTest(events=events, updates=updates):
                corroborate_shots(events, updates)
                self.assertTrue(all(event["status"] == "REVIEW" for event in events))
