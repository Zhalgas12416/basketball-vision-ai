import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from adapters.video import VideoFrame
from identification.jersey_reentry import reacquire_jerseys


class JerseyReentryTests(unittest.TestCase):
    def setUp(self):
        self.rows = []
        self.frames = []
        rng = np.random.default_rng(121)
        for i in range(8):
            timestamp = 1 + i * .08 if i < 4 else 5 + (i - 4) * .08
            anchor = i < 4
            track = "D1" if anchor else "D2"
            number = "15" if anchor or i == 4 else None
            self.rows.append(dict(
                clip_id="clip", temp_track_id=track, frame_id=i, timestamp_s=timestamp,
                box=(0, 0, 40, 96), x1=0, y1=0, x2=40, y2=96, team="A", prior_team="A",
                prior_id=track, provenance="DETECTED", number_read=number, read_score=.9 if number else 0.,
                player_id="A#15" if anchor else track, live_id="A#15" if anchor else track,
                vote=anchor or i == 4, identity_confidence=.9 if anchor else None,
            ))
            pixels = rng.integers(0, 256, (48, 20), dtype=np.uint8).repeat(2, axis=0).repeat(2, axis=1)
            self.frames.append(VideoFrame(i, timestamp, Image.fromarray(pixels).convert("RGB")))

    def test_reentry_requires_fresh_consistent_votes_and_preserves_live_ids(self):
        live = [r["live_id"] for r in self.rows]
        numbers = [r["number_read"] for r in self.rows]
        with patch("identification.jersey_reentry.torso_feature", return_value=np.array([.1, .1, .1])), patch(
            "identification.jersey_reentry.read_dark_pair", return_value=("15", .92, .11)
        ):
            result = reacquire_jerseys(self.rows, self.frames, read_spacing=.06)
        self.assertEqual(result[0]["vote_frames"], [4, 5, 6, 7])
        self.assertEqual(result[0]["offline_rows_added"], 4)
        self.assertEqual([r["player_id"] for r in self.rows], ["A#15"] * 8)
        self.assertEqual([r["live_id"] for r in self.rows], live)
        self.assertEqual([r["number_read"] for r in self.rows], numbers)

    def test_competing_read_or_overlapping_anchor_withholds_reentry(self):
        for conflicting_row in (
            dict(self.rows[-1], temp_track_id="D3", number_read="15"),
            dict(self.rows[-1], temp_track_id="D1", number_read=None),
        ):
            with self.subTest(track=conflicting_row["temp_track_id"]):
                rows = [dict(row) for row in self.rows] + [conflicting_row]
                with patch("identification.jersey_reentry.read_dark_pair") as read:
                    self.assertEqual(reacquire_jerseys(rows, self.frames, read_spacing=.06), [])
                read.assert_not_called()

    def test_disagreement_in_fresh_reads_or_kit_withholds_reentry(self):
        for number, returning_kit in (("13", [.1, .1, .1]), ("15", [.1, .1, .6])):
            with self.subTest(number=number, kit=returning_kit):
                rows = [dict(row) for row in self.rows]
                with patch("identification.jersey_reentry.torso_feature",
                           side_effect=[np.array([.1, .1, .1])] * 4 + [np.array(returning_kit)] * 4), patch(
                    "identification.jersey_reentry.read_dark_pair", return_value=(number, .92, .11)
                ):
                    self.assertEqual(reacquire_jerseys(rows, self.frames, read_spacing=.06), [])
                self.assertEqual([r["player_id"] for r in rows[4:]], ["D2"] * 4)
