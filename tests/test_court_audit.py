"""Synthetic SkillCorner-shaped records only."""

import unittest

from evaluation import court_audit as a


def team(k):
    return {
        "teamId": k,
        "teamName": str(k),
        "players": [{"playerId": k + 10, "jersey": "00"}],
    }


META = {"gameId": 114243, "homeTeam": team(1), "awayTeam": team(2)}
BALL = {"xyz": [-10, 5, -1], "speed": 2, "isDetected": 0.0, "predError": 3}
PERSON = dict(BALL, playerId=11, jersey="00", xyz=[-1, 1, 0], isDetected=1)


def frame(i, **changes):
    return {
        "frameIdx": i,
        "wallClock": i * 40,
        "gameClock": 600.0,
        "gameClockStopped": True,
        "period": 1,
        "homePlayers": [],
        "awayPlayers": [],
        "ball": {},
        "shotClock": None,
    } | changes


def event(i, made=True, **fields):
    return {
        "id": str(i),
        "gameId": 114243,
        "offTeamId": 1,
        "defTeamId": 2,
        "shooterId": 11,
        "period": 1,
        "outcome": made,
        "frame": i,
        "wallClock": i * 40,
    } | fields


class AuditTests(unittest.TestCase):
    def parse(self, *rows):
        return list(a.frames(iter(rows), META))

    def test_native_axes_and_height(self):
        row = self.parse(frame(7, ball=BALL, homePlayers=[PERSON]))[0]
        self.assertEqual(row["wall_ms"], 280)
        self.assertEqual(row["ball"]["x_m"], -10 * 0.3048)
        self.assertEqual(row["ball"]["y_m"], 5 * 0.3048)
        self.assertEqual(row["ball"]["z_m"], -0.3048)
        self.assertEqual(row["ball"]["error_m"], 3 * 0.3048)
        self.assertEqual(row["players"][0]["speed_mps"], 2 * 0.3048)
        self.assertEqual(row["players"][0]["id"], 11)
        self.assertEqual(row["players"][0]["jersey"], "00")
        self.assertTrue(row["players"][0]["detected"])
        self.assertFalse(row["ball"]["detected"])
        for field in (
            "bbox_xyxy",
            "image_to_court",
            "ball_u",
            "ball_v",
            "controller",
            "possession",
        ):
            self.assertNotIn(field, row)
            self.assertNotIn(field, row["players"][0])

    def test_empty_partial_and_gaps(self):
        rows = self.parse(
            frame(0),
            frame(3, homePlayers=[PERSON]),
            frame(4, ball=dict(BALL, isDetected=1.0)),
        )
        self.assertEqual([r["frame"] for r in rows], [0, 3, 4])
        self.assertEqual(rows[0]["players"], [])
        self.assertIsNone(rows[0]["ball"])
        self.assertIsNone(rows[1]["ball"])
        self.assertTrue(rows[2]["ball"]["detected"])
        self.assertIsNone(rows[0]["shot_s"])

    def test_monotonicity_and_period_reset(self):
        for bad in (frame(1), frame(0), frame(2, wallClock=40), frame(3, wallClock=39)):
            with self.assertRaises(ValueError):
                self.parse(frame(1), bad)
        rows = self.parse(frame(1, gameClock=0.0), frame(2, period=2))
        self.assertEqual(rows[-1]["game_s"], 600.0)

    def test_duplicates_unknown_and_invalid(self):
        for bad in (
            frame(0, homePlayers=[PERSON, PERSON]),
            frame(0, awayPlayers=[PERSON]),
            frame(0, ball=dict(BALL, isDetected=2)),
            frame(0, ball=dict(BALL, xyz=[0, None, 2])),
        ):
            with self.assertRaises(ValueError):
                self.parse(bad)
        with self.assertRaises(ValueError):
            list(a.frames([], dict(META, awayTeam=team(1))))

    def test_fga_foul_and_and_one(self):
        shots = [
            event(1, three=True, fouled=True),
            event(2, False, three=False, fouled=True),
            event(3, False, three=True, fouled=False),
            event(4, three=False, fouled=False),
        ]
        home = a.score(
            META, {"shots": shots, "free_throws": [event(5), event(6, False)]}
        )["home"]
        self.assertEqual(
            [
                home[k]
                for k in (
                    "shots",
                    "fga",
                    "excluded",
                    "fg2m",
                    "fg3m",
                    "fta",
                    "ftm",
                    "points",
                )
            ],
            [4, 3, 1, 1, 1, 2, 1, 6],
        )

    def test_bad_events(self):
        for rows in ([event(1), event(1)], [event(1, gameId=3)], [event(1, "false")]):
            with self.assertRaises(ValueError):
                a.score(META, {"shots": [], "free_throws": rows})

    def test_stream_counts_and_nulls(self):
        import gzip
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "sample.gz"
            out = Path(tmp) / "court.parquet"
            with gzip.open(source, "wt") as f:
                for row in [
                    frame(0),
                    frame(2, ball=BALL),
                    frame(3, homePlayers=[PERSON]),
                ]:
                    print(json.dumps(row), file=f)
            events = {"shots": [], "free_throws": [event(2), event(1)]}
            c = a.stream(source, META, events, out)["counts"]
            self.assertEqual(c["missing_indices"], 1)
            self.assertEqual(c["unlinked_anchors"], 1)
            self.assertEqual(c["ft_linked"], 1)
            self.assertEqual(c["ft_observed_ball"], 0)
            self.assertIn("ball_detected", c)
            rows = a.pq.read_table(out).to_pylist()
            self.assertEqual(
                rows,
                self.parse(
                    frame(0), frame(2, ball=BALL), frame(3, homePlayers=[PERSON])
                ),
            )

    def test_reject_mismatched_pin(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "114243_game_data.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                a.audit(root)
            self.assertFalse(list(root.glob("audit-*")))
