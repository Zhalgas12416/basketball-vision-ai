"""Append independently confirmed offline jersey re-entries to a frozen video run."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfile

import cv2
import pyarrow as pa
import pyarrow.parquet as pq

from adapters.player_recovery import iou
from adapters.video import iter_frames
from configs import player_recovery as cfg
from scripts.experimental_pipeline import jersey_stage
from identification.jersey_reentry import MAX_REENTRY_GAP_S, _observation
from identification.track_stitcher import split_track
from scripts.team_run import dump


def grouped(rows):
    tracks = defaultdict(list)
    for row in rows:
        tracks[row["temp_track_id"]].append(row)
    return tracks


def number(row, field="player_id"):
    value = row[field]
    return value.split("-")[0] if "#" in value else None


def reconcile(base, dense, extension):
    """Require a distinct anchor and an independently confirmed overlapping return."""
    tracks, later = grouped(base), grouped(extension)
    frozen_fields = ("frame_id", "temp_track_id", "timestamp_s", "box", "team")
    if len(base) != len(dense) or any(
            any(a[k] != b[k] for k in frozen_fields) for a, b in zip(base, dense)):
        raise ValueError("Dense replay changed frozen tracks, boxes or team decisions")
    reserved_tracks = {r["temp_track_id"] for r in base if number(r) or number(r, "live_id")}
    reserved_ids = {n for r in base for n in (number(r), number(r, "live_id")) if n}
    anchors = defaultdict(set)
    for r in dense:
        identity = number(r)
        if identity:
            anchors[identity].add(r["temp_track_id"])
    dense_tracks = grouped(dense)
    last_primary = max(r["frame_id"] for r in base)
    first_extension = min(r["frame_id"] for r in extension)
    last_extension = max(r["frame_id"] for r in extension)
    proposals = defaultdict(list)
    for future_track, new_rows in later.items():
        names = {r["player_id"] for r in new_rows if number(r)}
        if len(names) != 1:
            continue
        identity = next(iter(names))
        team, digits = identity.split("#")
        if len(digits) != 2 or not digits.isdigit() or identity in reserved_ids or len(anchors[identity]) != 1:
            continue
        votes = [r["frame_id"] for r in new_rows if r["vote"] and r["number_read"] == digits
                 and r["player_id"] == identity and r["team"] == team]
        if len(set(votes)) < cfg.MIN_VOTES or max(votes) <= last_primary:
            continue
        anchor = next(iter(anchors[identity]))
        if anchor in reserved_tracks:
            continue
        observed = {r["frame_id"]: r for r in new_rows}
        overlap = defaultdict(int)
        for track, rows in tracks.items():
            for r in rows:
                match = observed.get(r["frame_id"])
                if match and abs(match["timestamp_s"] - r["timestamp_s"]) <= 1e-6 and iou(r["box"], match["box"]) >= .90:
                    overlap[track] += 1
        if len(overlap) != 1:
            continue
        returned, count = next(iter(overlap.items()))
        if returned == anchor or returned in reserved_tracks or count < cfg.MIN_VOTES:
            continue
        items = tracks[returned]
        # Compare all simultaneous boxes and veto any other extension track
        # that independently occupies the same native pixels.
        shared = {r["frame_id"]: r for r in items if first_extension <= r["frame_id"] <= last_extension}
        if (len(shared) != count or any(r["team"] != team for r in items)
                or any(observed[f]["player_id"] != identity or observed[f]["team"] != team for f in shared)):
            continue
        if any(r["temp_track_id"] != future_track and r["frame_id"] in shared
               and iou(r["box"], shared[r["frame_id"]]["box"]) >= .90 for r in extension):
            continue
        if len(list(split_track([_observation(r) for r in items]))) != 1:
            continue
        if not 0 < items[0]["timestamp_s"] - tracks[anchor][-1]["timestamp_s"] <= MAX_REENTRY_GAP_S:
            continue
        hints = {r["number_read"] for r in items if r["number_read"]}
        if hints != {digits}:
            continue
        if any(number(r) and r["player_id"] != identity for r in dense_tracks[anchor]):
            continue
        supported = {r["frame_id"] for r in dense_tracks[anchor] if number(r) == identity}
        anchor_rows = [r for r in tracks[anchor] if r["frame_id"] in supported and r["team"] == team]
        if anchor_rows:
            proposals[identity].append((anchor, returned, anchor_rows + items, count, votes))
    uses = Counter(track for choices in proposals.values() for anchor, returned, *_ in choices for track in (anchor, returned))
    changes = []
    for identity, choices in sorted(proposals.items()):
        if len(choices) != 1:
            continue
        anchor, returned, rows, count, votes = choices[0]
        if uses[anchor] != 1 or uses[returned] != 1:
            continue
        for row in rows:
            changes.append(dict(frame_id=row["frame_id"], track=row["temp_track_id"],
                                before=row["player_id"], after=identity, overlap=count,
                                return_vote_frames=votes))
            row.update(player_id=identity, identity_confidence=None)
    return changes


def run(primary, extension, video, out):
    summary = json.loads((primary/"summary.json").read_text(encoding="utf-8"))
    latter = json.loads((extension/"summary.json").read_text(encoding="utf-8"))
    with video.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if {summary["video_sha256"], latter["video_sha256"]} != {digest} or summary["policy_sha256"] != latter["policy_sha256"]:
        raise ValueError("Both inputs require the same native video and frozen team policy")
    if not summary["start"] < latter["start"] < summary["end"] < latter["end"]:
        raise ValueError("Expected an overlapping extension of the primary native interval")
    table = pq.read_table(primary/"team_timeline.parquet")
    base = table.to_pylist()
    dense = [dict(r) for r in base]
    cv2.setNumThreads(4)
    jersey_stage(dense, iter_frames(video, summary["start"], summary["end"]), bridge_gaps=True,
                 read_spacing=0., guarded_readers=True, light_read_spacing=0.)
    changes = reconcile(base, dense, pq.read_table(extension/"team_timeline.parquet").to_pylist())
    out.mkdir(parents=True, exist_ok=False)
    for name in ("frames.parquet", "tracks.parquet"):
        copyfile(primary/name, out/name)
    pq.write_table(pa.Table.from_pylist(base, schema=table.schema), out/"team_timeline.parquet")
    summary["cross_window_identity_rows"] = len(changes)
    summary["identity"]["offline_identified_rows"] = sum(number(r) is not None for r in base)
    dump(out/"summary.json", summary)
    dump(out/"cross_window_identity_changes.json", changes)
    return len(changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "extension", "video", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(f"Offline rows added: {run(args.primary, args.extension, args.video, args.out)}")
