"""Controlled team, transfer, gap and synchronization cases without game footage."""

from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from adapters.base_tracker import Observation, encode_mask
from adapters.track_cache import read_tracks, write_tracks
from events.possession import possessions
from identification.teams import cluster_teams, sample_teams, torso_feature
from main import main
from visualization.review import read_review


def player(key, x, i=0, mask=None):
    return Observation("test", i, i/60, "player", (x-20, 0, x+20, 100),
                       "synthetic", temp_track_id=key, mask_rle=mask)


def scene(sequence, *, teams=None, excluded=(), jump=None):
    frames = []
    for n, code in enumerate(sequence):
        i = n + (60 if jump is not None and n >= jump else 0)
        people = [player("one", 40, i), player("two", 200, i)]
        if code == "g":
            people.pop(0)
        if code == "c":
            people.append(player("other", 43, i))
        u = {"a": 40, "b": 200, "c": 40, "f": 110, "g": 40}.get(code)
        ball = Observation("test", i, i/60, "basketball",
                           None if u is None else (u-5, 31, u+5, 41),
                           "missing" if u is None else "synthetic")
        frames.append((people, ball))
    return list(possessions(frames, teams or {"one": "A", "two": "A"}, excluded))


class PossessionTests(unittest.TestCase):
    def test_lock_flight_and_pass_only_once(self):
        rows = scene("aaaaaffbbbbbbb")
        self.assertEqual([r["state"] for r in rows[:7]],
                         ["PENDING"]*4 + ["PLAYER_CONTROL"] + ["IN_FLIGHT"]*2)
        self.assertEqual([(r["event"], r["from_id"], r["controller"])
                          for r in rows if r["event"]], [("PASS_CANDIDATE", "one", "two")])

    def test_opponent_change_is_only_a_candidate(self):
        rows = scene("aaaaaffbbbbb", teams={"one": "A", "two": "B"})
        self.assertEqual(rows[-1]["event"], "OPPONENT_CHANGE_CANDIDATE")

    def test_abstain_when_evidence_is_broken(self):
        for seq in ("aaaaaff?bbbbb", "aaaaaffcbbbbb", "aaaaafbbbbb", "aaaaabbbbb",
                    "aaaaaffaaaaa", "aaaaaffabbbbb", "aaaaaffaffbbbbb", "aaaaa"+"f"*80+"bbbbb"):
            with self.subTest(seq=seq):
                self.assertFalse(any(r["event"] for r in scene(seq)))
        self.assertIsNone(scene("aaaaaffbbbbb", jump=7)[-1]["event"])
        self.assertIsNone(scene("aaaaaffbbbbb", teams={"one": "A"})[-1]["event"])

    def test_short_lost_track_is_not_a_release(self):
        rows = scene("aaaaagga")
        self.assertEqual([r["state"] for r in rows[-3:]],
                         ["TRACK_GAP", "TRACK_GAP", "PLAYER_CONTROL"])
        self.assertIsNone(rows[-2]["controller"])
        self.assertEqual(scene("aaaaaggggga")[-1]["state"], "PENDING")
        self.assertEqual(scene("aaaaa?a")[-1]["state"], "PENDING")
        self.assertEqual(scene("aaaaagbbbbb")[-1]["event"], None)

    def test_excluded_and_ambiguous_frames(self):
        self.assertEqual(scene("aaaaa", excluded={"one"})[-1]["state"], "EXCLUDED")
        self.assertEqual(scene("cccccc")[-1]["state"], "CONTESTED")
        self.assertEqual(scene("ff")[0]["state"], "UNASSIGNED")


class TeamTests(unittest.TestCase):
    def test_mask_removes_bright_background_on_smaller_preview(self):
        pixels = np.full((100, 100, 3), 230, dtype=np.uint8)
        pixels[:, 36:40] = 10
        pixels[:, 40:44] = 60
        image = Image.fromarray(pixels)
        mask = np.zeros((200, 200), dtype=bool)
        mask[:, 72:88] = True
        p = Observation("test", 0, 0, "player", (60, 0, 100, 200), "synthetic",
                        temp_track_id="p", mask_rle=encode_mask(mask))
        feature = torso_feature(image, p, (200, 200))
        self.assertLess(feature[2], 0.25)
        self.assertIsNone(torso_feature(Image.new("RGB", image.size), p, (200, 200)))

    def test_overlapping_players_rejected_before_clustering(self):
        image = Image.fromarray(np.random.default_rng(23).integers(0, 255, (100, 180, 3), dtype="uint8"))
        samples = defaultdict(list)
        sample_teams(image, [player("a", 40), player("b", 42), player("c", 120)],
                     image.size, set(), samples)
        self.assertEqual(list(samples), ["c"])

    def test_mixed_and_sparse_tracks_abstain(self):
        dark, light = [0, 0, 0.2], [0, 0, 0.8]
        samples = {"a": [dark]*3, "b": [light]*30, "c": [dark, light]*5, "d": [light]}
        teams = cluster_teams(samples)
        self.assertEqual([t["team"] for t in teams.values()], ["A", "B", None, None])
        self.assertIsNone(cluster_teams({"a": [dark]*3, "b": [dark]*3})["a"]["team"])


class AnalyzeCommandTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))
        self.run_dir = self.root / "demo"
        main(["demo", "--out", str(self.run_dir)])

    def test_merged_analysis_uses_secondary_ball_and_original_player_ids(self):
        other = self.root / "alt"
        other.mkdir()
        (other / "calibration.json").write_bytes((self.run_dir / "calibration.json").read_bytes())
        rows = []
        for r in read_tracks(self.run_dir / "tracks.parquet"):
            if r.temp_track_id == "A1":
                x, y, _, _ = r.bbox_xyxy
                rows.append(Observation("demo", r.frame_id, r.timestamp_s, "basketball",
                                        (x+12, y+20, x+22, y+30), "synthetic"))
        write_tracks(other / "tracks.parquet", rows)
        out = self.root / "result"
        main(["analyze", str(self.run_dir), "--ball-run", str(other), "--out", str(out)])
        review = read_review(out / "review.html")
        self.assertEqual({v["team"] for v in review["teams"].values()}, {"A", "B"})
        self.assertEqual(review["moments"][0]["frame_id"], 4)
        self.assertEqual(review["frames"][-1]["control"]["controller"], "A1")
        self.assertIsNotNone(review["frames"][0]["ball"])
        with (out / "possession.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 48)
        self.assertEqual(json.loads((out / "summary.json").read_text())["ball_detections"], 48)
        write_tracks(other / "tracks.parquet", rows[:-1])
        bad = self.root / "bad"
        with self.assertRaises(SystemExit):
            main(["analyze", str(self.run_dir), "--ball-run", str(other), "--out", str(bad)])
        self.assertFalse(bad.exists())

    def test_unknown_exclusion_fails(self):
        with self.assertRaises(SystemExit):
            main(["analyze", str(self.run_dir), "--exclude-tracks", "unknown",
                  "--out", str(self.root / "bad")])
