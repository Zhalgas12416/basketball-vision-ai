"""Stream compact track observations across independent inference passes."""

from collections.abc import Iterable, Iterator
from itertools import batched
from numbers import Integral
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.parquet as pq

from .base_tracker import Observation


# Explicit types keep an opening stretch of missing detections from fixing a
# column's type to null. Observation validates the length of each non-null box.
TRACK_SCHEMA = pa.schema([
    pa.field("clip_id", pa.string(), nullable=False),
    pa.field("frame_id", pa.int64(), nullable=False),
    pa.field("timestamp_s", pa.float64(), nullable=False),
    pa.field("label", pa.string(), nullable=False),
    pa.field("bbox_xyxy", pa.list_(pa.float64())),
    pa.field("source", pa.string(), nullable=False),
    pa.field("confidence", pa.float64()),
    pa.field("temp_track_id", pa.string()),
    pa.field("mask_rle", pa.struct([
        pa.field("size", pa.list_(pa.int64()), nullable=False),
        pa.field("counts", pa.list_(pa.int64()), nullable=False),
        pa.field("order", pa.string(), nullable=False),
    ])),
])


def write_tracks(
    path: str | Path, observations: Iterable[Observation], *, batch_size: int = 256
) -> int:
    """Write one pass over the iterable, replacing the old file only on success."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    count = 0
    try:
        with temp, pq.ParquetWriter(temp, TRACK_SCHEMA, compression="zstd") as writer:
            for rows in batched(observations, batch_size):
                if not all(isinstance(row, Observation) for row in rows):
                    raise TypeError("Expected an iterable of Observation rows")
                # A shallow view keeps RLE lists compressed and avoids a deep copy.
                table = pa.Table.from_pylist([vars(row) for row in rows], schema=TRACK_SCHEMA)
                writer.write_table(table)
                count += len(rows)
        Path(temp.name).replace(path)
    except BaseException:
        Path(temp.name).unlink(missing_ok=True)
        raise
    return count


def read_tracks(path: str | Path) -> Iterator[Observation]:
    """Yield validated rows in write order without loading the full clip."""
    with pq.ParquetFile(path) as file:
        if not file.schema_arrow.equals(TRACK_SCHEMA):
            raise ValueError("Incompatible track cache schema")
        for batch in file.iter_batches(batch_size=256):
            for row in batch.to_pylist():
                yield Observation(**row)
