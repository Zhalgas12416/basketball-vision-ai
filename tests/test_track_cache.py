import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from adapters.base_tracker import Observation, encode_mask
from adapters.track_cache import TRACK_SCHEMA, read_tracks, write_tracks


class TrackCacheTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "new" / "tracks.parquet"
        self.gap = Observation("clip", 0, 0.0, "basketball", None, "missing")
        self.player = Observation(
            "clip", 1, 1 / 59.94, "player", (0.25, 0.5, 3.0, 2.0), "sam",
            0.923456789, "04", encode_mask([[1, 0, 1], [0, 0, 1]]),
        )

    def test_empty_cache_has_a_stable_schema(self):
        self.assertEqual(write_tracks(self.path, iter(())), 0)
        self.assertEqual(list(read_tracks(self.path)), [])
        schema = pq.read_schema(self.path)
        self.assertTrue(schema.equals(TRACK_SCHEMA))
        self.assertTrue(pa.types.is_list(schema.field("bbox_xyxy").type))
        self.assertTrue(pa.types.is_struct(schema.field("mask_rle").type))

    def test_null_first_batch_then_masked_and_box_only_observations(self):
        ball = Observation("clip", 1, 1 / 59.94, "basketball", (2, 3, 4, 6), "fallback")
        rows = [self.gap, self.player, ball]
        self.assertEqual(write_tracks(self.path, iter(rows), batch_size=1), 3)
        self.assertEqual(pq.read_metadata(self.path).num_row_groups, 3)
        self.assertEqual(list(read_tracks(self.path)), rows)
        self.assertEqual(write_tracks(self.path, [self.player]), 1)
        self.assertEqual(list(read_tracks(self.path)), [self.player])

    def test_interrupted_pass_preserves_existing_cache(self):
        def broken_stream():
            yield self.player
            raise RuntimeError("interrupted")

        write_tracks(self.path, [self.gap])
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            write_tracks(self.path, broken_stream(), batch_size=1)
        self.assertEqual(list(read_tracks(self.path)), [self.gap])
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_invalid_batch_size_and_wrong_schema(self):
        for size in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                write_tracks(self.path, [], batch_size=size)
        self.path.parent.mkdir()
        pq.write_table(pa.table({"other": [1]}), self.path)
        with self.assertRaisesRegex(ValueError, "schema"):
            list(read_tracks(self.path))
