import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from adapters.base_tracker import Observation
from adapters.video import VideoFrame
from identification.lower_leg_role import lower_leg_vetoes
from scripts.timeline_run import arrays, assemble, controls, join, join_experimental, reconstruct, reference_role_vetoes, write_csv


def frame(i, visible=True):
    player = Observation("clip", i, i/60, "player", (10, 10, 50, 110),
                         "synthetic", 1., "A#8")
    ball = Observation("clip", i, i/60, "basketball", (28, 44, 32, 48),
                       "synthetic", 1.) if visible else Observation(
                           "clip", i, i/60, "basketball", None, "missing")
    return [player], ball


class TimelineTests(unittest.TestCase):
    def test_gap_ca_preserves_sensor_coordinates_and_noise(self):
        z = np.array([[30, 30], [31, 29], [35, 32], [np.nan, np.nan]])
        result = reconstruct(np.arange(4)/60, z, "gap_ca", sigma=3)
        np.testing.assert_equal(result["xy"][:3], z[:3])
        np.testing.assert_equal(result["cov"][2], 9*np.eye(2))
        self.assertEqual(result["provenance"][-1], "PREDICTED")
        self.assertFalse(result["accepted"][-1])

    def test_raw_keeps_gaps_and_empty_player_frame(self):
        seq = [([], frame(0, False)[1]), frame(1)]
        t, z = arrays(seq)
        self.assertTrue(np.isnan(z[0]).all())
        np.testing.assert_equal(z[1], [30, 46])
        timeline, balls, flat = assemble(seq, [dict(frame_id=1, player_id="A#8")],
                                         {}, z, reconstruct(t, z, "raw"))
        self.assertIsNone(balls[0]["u"])
        self.assertEqual([r["raw_state"] for r in timeline], [r["state"] for r in timeline])
        with TemporaryDirectory() as folder:
            path = Path(folder)/"table.csv"
            write_csv(path, flat)
            self.assertEqual(len(path.read_text().splitlines()), 3)

    def test_forecasts_cannot_lock_or_extend_control_indefinitely(self):
        for n in (0, 4, 6):
            seq = [frame(i, i < n) for i in range(n+6)]
            rows = [dict(timestamp_s=i/60, accepted=i < n, u=30, v=46,
                         raw_u=30, raw_v=46, cov_uu=1, cov_vv=1) for i in range(len(seq))]
            states = list(controls(seq, rows, {"A#8": "A"}))
            self.assertEqual(states[n]["state"], "CONTROL_GRACE" if n == 6 else "MISSING")
            self.assertIsNone(states[-1]["controller"])
            rows[n]["cov_uu"] = 10000
            self.assertIsNone(list(controls(seq, rows, {}))[n]["controller"])

    def test_identity_misalignment_and_duplicate(self):
        model = {"reference": {"frame_id": 0, "region": [0, 0, 1, 1]}}
        with TemporaryDirectory() as folder, patch("scripts.timeline_run.aligned_frames", return_value=[frame(0)]):
            path = Path(folder)
            for count, msg in [(1, "misaligned"), (2, "Non-unique")]:
                (path/"identities.csv").write_text(
                    "frame_id,timestamp_s,temp_track_id,player_id\n"+"0,0.1,D2,A#8\n"*count)
                with self.assertRaisesRegex(ValueError, msg):
                    join(path, path, model)

    def test_experimental_roles_and_persistent_ids_feed_native_analytics(self):
        ref = {"clip_id": "clip", "frame_id": 0, "image_size": [120, 120],
               "region": [0, 0, 120, 120], "units": "test"}
        model = {"reference": ref, "image_to_court": np.eye(3)}
        with TemporaryDirectory() as folder, patch("scripts.timeline_run.frame_groups", return_value=[frame(0)]):
            path = Path(folder)
            metadata = dict(frame_id=0, timestamp_s=0., width=120, height=120)
            pq.write_table(pa.Table.from_pylist([metadata]), path/"frames.parquet")
            row = dict(frame_id=0, timestamp_s=0., box=[10, 10, 50, 110], original_source="synthetic",
                       confidence_detector=1., team="A", temp_track_id="D1", player_id="A#8")
            official = dict(row, team="NONPLAYER", temp_track_id="D2", player_id="D2")
            pq.write_table(pa.Table.from_pylist([row, official]), path/"team_timeline.parquet")
            seq, players, teams = join_experimental(path, path, model)
            self.assertEqual([(p.temp_track_id, p.label) for p in seq[0][0]],
                             [("A#8", "player"), ("D2", "referee")])
            self.assertEqual([(p["temp_track_id"], p["persistent_id"]) for p in players], [("D1", "A#8")])
            self.assertEqual(teams, {"A#8": "A"})
            self.assertEqual((players[0]["X"], players[0]["Y"]), (30., 110.))

            with patch("scripts.timeline_run.lower_leg_vetoes", return_value={(0, "D1")}):
                gated, positions, _ = join_experimental(path, path, model, role_video=path)
            self.assertEqual(gated[0][0][0].label, "referee")
            self.assertEqual(positions, [dict(players[0], possession_role_veto=True)])

            for conflicting_team, expected_team in (("AMBIGUOUS", None), ("B", "B")):
                conflict = dict(row, team=conflicting_team, temp_track_id="D3")
                pq.write_table(pa.Table.from_pylist([row, conflict]), path/"team_timeline.parquet")
                seq, positions, teams = join_experimental(path, path, model)
                self.assertEqual([p.temp_track_id for p in seq[0][0]], ["A#8", "D3"])
                self.assertIsNone(positions[1]["persistent_id"])
                self.assertEqual(teams, {"A#8": "A", "D3": expected_team})

            duplicate = dict(row, temp_track_id="D3")
            pq.write_table(pa.Table.from_pylist([row, duplicate]), path/"team_timeline.parquet")
            with self.assertRaisesRegex(ValueError, "Duplicate experimental player identity"):
                join_experimental(path, path, model)

            pq.write_table(pa.Table.from_pylist([dict(metadata, timestamp_s=.1)]), path/"frames.parquet")
            with self.assertRaisesRegex(ValueError, "matching native frame"):
                join_experimental(path, path, model)

    def test_lower_leg_gate_uses_past_samples_and_resets_after_track_gap(self):
        size = 100
        metadata = {i: dict(timestamp_s=i/60, width=size, height=size) for i in range(65)}
        actor = dict(clip_id="clip", temp_track_id="D1", box=(0, 0, size, size), original_source="synthetic")
        rows = {i: [dict(actor, timestamp_s=i/60)] if i <= 28 or i >= 52 else [] for i in metadata}
        dark_legs = np.full((size, size, 3), 200, dtype=np.uint8)
        dark_legs[68:81, 25:75] = 10
        image = Image.fromarray(dark_legs)
        frames = [VideoFrame(i, i/60, image) for i in range(0, 65, 4)]
        with patch("identification.lower_leg_role.iter_frames", return_value=iter(frames)):
            vetoes = lower_leg_vetoes(metadata, rows, Path("video"))
        self.assertEqual(vetoes, {(i, "D1") for i in range(20, 29)})

    def test_role_reference_matches_native_boxes_and_withholds_ambiguous_claims(self):
        seq = [frame(0), frame(1)]
        frames = {i: dict(timestamp_s=i/60) for i in range(2)}
        one = dict(temp_track_id="D7", box=(10, 10, 50, 110))
        duplicate = dict(one, temp_track_id="D8")
        far = dict(temp_track_id="A#8", box=(75, 10, 110, 110))
        rows = {0: [one, far], 1: [one, duplicate]}
        with TemporaryDirectory() as folder, patch("scripts.timeline_run.frame_groups", return_value=seq):
            cache = Path(folder)
            roles = cache/"roles.csv"
            roles.write_text("clip_id,temp_track_id,first,last,role\nclip,A#8,0,1,referee\n")
            vetoes = reference_role_vetoes(roles, cache, {"clip_id": "clip"}, frames, rows)
            self.assertEqual(vetoes, {(0, "D7")})
            frames[0]["timestamp_s"] = .1
            with self.assertRaisesRegex(ValueError, "timestamp"):
                reference_role_vetoes(roles, cache, {"clip_id": "clip"}, frames, rows)
