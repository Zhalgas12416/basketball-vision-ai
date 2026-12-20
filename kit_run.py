"""Optional offline kit pass for navy versus white/green. Inputs stay unchanged."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from adapters.player_motion import assignment
from adapters.player_recovery import box, crop, iou
from events.ball_player_association import sources
from identification.kit_identity import refine


def evaluate(rows, labels):
    """Partial box annotations, matched one-to-one without consulting identities."""
    truth, tracks = defaultdict(list), defaultdict(list)
    for r in labels:
        if r["uncertainty"] != "high" and r["visibility"] != "occluded":
            truth[int(r["frame_id"])].append(r)
    for r in rows:
        tracks[r["frame_id"]].append(r)
    totals = Counter()
    subjects = defaultdict(Counter)
    for fid, refs in truth.items():
        obs = tracks[fid]
        costs = np.array([[1-iou(tuple(float(x[k]) for k in ("x1","y1","x2","y2")), box(y))
                           for y in obs] for x in refs])
        hits = dict(assignment(costs, .5)) if obs else {}
        for i, ref in enumerate(refs):
            counts = subjects[ref["team"] + "#" + ref["number"]]
            counts["total"] += 1
            if i not in hits:
                counts["missing_box"] += 1
                continue
            row = obs[hits[i]]
            counts["matched"] += 1
            counts["team_correct" if row["team"] == ref["team"] else
                   "team_wrong" if row["team"] else "team_unknown"] += 1
            jersey = row["player_id"].split("-")[0]
            counts["correct" if jersey == ref["team"] + "#" + ref["number"] else
                   "wrong" if "#" in jersey else "unknown"] += 1
    for values in subjects.values():
        totals.update(values)
    return dict(total=totals, subjects=subjects)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "timeline", "tracks", "out", "roles", "labels"):
        parser.add_argument("--"+name, type=Path, required=name not in ("roles", "labels"))
    parser.add_argument("--size", type=int, nargs=2, required=True, metavar=("WIDTH", "HEIGHT"))
    args = parser.parse_args()
    start = perf_counter()
    rows = pq.read_table(args.tracks).to_pylist()
    frames = pq.read_table(args.timeline).to_pylist()
    index = defaultdict(list)
    roles = read_csv(args.roles) if args.roles else []
    seen = set()
    for i, row in enumerate(rows):
        row.setdefault("role", None)
        key = row["frame_id"], row["temp_track_id"]
        if key in seen:
            raise ValueError("Duplicate track observation")
        seen.add(key)
        index[key[0]].append(i)
        for role in roles:
            if (role["clip_id"] == row["clip_id"] and role["temp_track_id"] == key[1]
                    and int(role["first"]) <= key[0] <= int(role["last"])):
                row["role"] = role["role"]
    parts = [None]*len(rows)
    for f in frames:
        f["size"] = args.size
    for f, image in zip(frames, sources(args.video, frames), strict=True):
        for i in index[f["frame_id"]]:
            r = rows[i]
            if r["clip_id"] != f["clip_id"] or abs(r["timestamp_s"]-f["timestamp_s"]) > 1e-6:
                raise ValueError("Track and timeline differ")
            x, y, u, v = box(r)
            if not (0 <= x < u <= args.size[0] and 0 <= y < v <= args.size[1]):
                raise ValueError("Invalid native player bounds")
            parts[i] = crop(image, (x,y,u,v)).copy()
    if any(part is None for part in parts):
        raise ValueError("Track outside timeline")
    ready = perf_counter()
    result = refine(rows, parts)
    report = dict(rows=len(rows), decode_s=ready-start, refine_s=perf_counter()-ready)
    for name, data in (("before", rows), ("after", result)):
        report[name] = dict(teams=sum(bool(r["team"]) for r in data),
                            jerseys=sum("#" in r["player_id"] for r in data))
    if args.labels:
        labels = read_csv(args.labels)
        report["reference"] = {name:evaluate(data, labels)
                               for name, data in (("before",rows), ("after",result))}
    args.out.mkdir(parents=True, exist_ok=False)
    pq.write_table(pa.Table.from_pylist(result), args.out/"kit_tracks.parquet")
    with (args.out/"review.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame_id","temp_track_id","team","kit_read","reason"])
        for r in result:
            if "#" not in r["player_id"] and r.get("role") not in ("referee", "official"):
                writer.writerow([r["frame_id"],r["temp_track_id"],r["team"],r["kit_read"],
                                 "unknown team" if not r["team"] else "overlap" if r["kit_crowded"]
                                 else "insufficient jersey evidence"])
    (args.out/"metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
