"""Offline SkillCorner 114243 schema audit. No video or event prediction."""

import argparse
import gzip
import hashlib
import json
import math
import tempfile
from collections import Counter, defaultdict
from itertools import batched
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

REV = "4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66"
SHA = {
    "game_data.json": "48cf4455ce9b5a918209aa7f2e786a1f86a8ead10fa5261a6f3a69eb9a64e1b6",
    "dynamic_events.json": "05189826c14f9d15b1a5ec5e21831ed1ad4c177785c108a4ea6fb3c2522ea60b",
    "tracking_data.jsonl.gz": "a150110f57c365940ae1da32243cf924628c443ea16a85336c8cc4a674e05c0e",
}
SIDES = ("home", "away")
METRE = 0.3048
FIELDS = {k: pa.float64() for k in ("x_m", "y_m", "z_m", "speed_mps", "error_m")}
FIELDS["detected"] = pa.bool_()
SCHEMA = pa.schema(
    {
        "frame": pa.int64(),
        "wall_ms": pa.int64(),
        "period": pa.int32(),
        "game_s": pa.float64(),
        "shot_s": pa.float64(),
        "stopped": pa.bool_(),
        "players": pa.list_(
            pa.struct(
                FIELDS | {"id": pa.int64(), "team": pa.int64(), "jersey": pa.string()}
            )
        ),
        "ball": pa.struct(FIELDS),
    },
    metadata={
        b"source": b"SkillCorner 114243",
        b"space": b"court center, metres, source axes",
    },
)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def number(x):
    check(type(x) in (int, float) and math.isfinite(x), "Invalid numerical value")
    return x


def roster(meta):
    teams = {}
    members = {}
    for side in SIDES:
        t = meta[side + "Team"]
        team = t["teamId"]
        check(type(team) is int and team not in teams, "Duplicate or invalid team")
        teams[team] = side
        for player in t["players"]:
            key = player["playerId"]
            check(
                type(key) is int and key not in members,
                "Duplicate or invalid roster ID",
            )
            members[key] = team
    return teams, members


def position(obj):
    x, y, z = obj["xyz"]
    flag = number(obj["isDetected"])
    check(flag in (0, 1), "Invalid detection flag")
    return {
        "x_m": number(x) * METRE,
        "y_m": number(y) * METRE,
        "z_m": number(z) * METRE,
        "speed_mps": number(obj["speed"]) * METRE,
        "error_m": number(obj["predError"]) * METRE,
        "detected": bool(flag),
    }


def frames(records, meta):
    _, members = roster(meta)
    last = None
    for r in records:
        i, ms, q = r["frameIdx"], r["wallClock"], r["period"]
        check(
            all(type(v) is int for v in (i, ms, q)) and i >= 0 and ms >= 0,
            "Invalid clocks",
        )
        check(
            last is None or (i > last[0] and ms > last[1]),
            f"Nonmonotone frame or elapsed time at {i}",
        )
        last = (i, ms)
        check(
            type(r["gameClockStopped"]) is bool and isinstance(r["ball"], dict),
            "Bad frame",
        )
        people = []
        seen = set()
        for side in SIDES:
            team = meta[side + "Team"]["teamId"]
            rows = r[side + "Players"]
            check(isinstance(rows, list), "Expected player array")
            for obj in rows:
                key = obj["playerId"]
                check(
                    type(key) is int and key not in seen and members.get(key) == team,
                    f"Duplicate or non-roster player at {i}",
                )
                seen.add(key)
                check(isinstance(obj["jersey"], str), "Expected string jersey")
                people.append(
                    position(obj) | {"id": key, "team": team, "jersey": obj["jersey"]}
                )
        yield {
            "frame": i,
            "wall_ms": ms,
            "period": q,
            "game_s": number(r["gameClock"]),
            "shot_s": None if r["shotClock"] is None else number(r["shotClock"]),
            "stopped": r["gameClockStopped"],
            "players": people,
            "ball": position(r["ball"]) if r["ball"] else None,
        }


def score(meta, events):
    teams, members = roster(meta)
    totals = {
        side: dict.fromkeys(
            ["shots", "fga", "excluded", "fg2m", "fg3m", "fta", "ftm", "points"], 0
        )
        for side in SIDES
    }
    seen = set()
    for kind in ("shots", "free_throws"):
        for e in events[kind]:
            token = e["id"]
            check(
                token and token not in seen and e["gameId"] == meta["gameId"],
                "Duplicate or wrong game",
            )
            seen.add(token)
            team = e["offTeamId"]
            check(
                {team, e["defTeamId"]} == set(teams)
                and members.get(e["shooterId"]) == team,
                f"Team or shooter mismatch: {token}",
            )
            t = totals[teams[team]]
            made = e["outcome"]
            check(type(made) is bool, "Invalid outcome")
            if kind == "free_throws":
                t["fta"] += 1
                t["ftm"] += int(made)
                t["points"] += int(made)
            else:
                check(
                    type(e["three"]) is bool and type(e["fouled"]) is bool,
                    "Invalid shot flags",
                )
                t["shots"] += 1
                if not made and e["fouled"]:
                    t["excluded"] += 1
                    continue
                t["fga"] += 1
                if made:
                    t["fg3m" if e["three"] else "fg2m"] += 1
                    t["points"] += 3 if e["three"] else 2
    return totals


def anchors(events):
    result = defaultdict(list)
    for e in events["shots"]:
        for prefix in ("start", "end"):
            result[e[prefix + "Frame"]].append(
                (prefix, e[prefix + "WallClock"], e["period"])
            )
    for e in events["free_throws"]:
        result[e["frame"]].append(("ft", e["wallClock"], e["period"]))
    return result


def stream(source, meta, events, out):
    links = anchors(events)
    counts = Counter(
        ball_detected=0, ball_extrapolated=0, player_detected=0, player_extrapolated=0
    )
    spans = defaultdict(Counter)
    observed = set()
    labels = {
        p["playerId"]: p["jersey"] for k in SIDES for p in meta[k + "Team"]["players"]
    }
    previous = None
    ranges = {}
    error = Counter()
    run = 0
    with (
        gzip.open(source, "rt", encoding="utf8") as f,
        pq.ParquetWriter(out, SCHEMA, compression="zstd") as writer,
    ):
        for batch in batched(frames(map(json.loads, f), meta), 1024):
            for r in batch:
                i, ms, q = r["frame"], r["wall_ms"], r["period"]
                if previous is None:
                    counts["first_frame"] = i
                    counts["first_ms"] = ms
                else:
                    gap = i - previous["frame"] - 1
                    counts["missing_indices"] += gap
                    counts["irregular_step"] += ms - previous["wall_ms"] != 40 * (
                        gap + 1
                    )
                    if previous["period"] != q:
                        counts["period_changes"] += 1
                        counts["clock_resets_at_change"] += (
                            r["game_s"] > previous["game_s"]
                        )
                    else:
                        counts["clock_increases"] += r["game_s"] > previous["game_s"]
                    if gap or previous["period"] != q:
                        run = 0
                previous = r
                counts["offset_from_25fps"] += ms != i * 40
                counts["stopped"] += r["stopped"]
                counts["null_shot_clock"] += r["shot_s"] is None
                people, ball = r["players"], r["ball"]
                empty = not people and ball is None
                bucket = spans[q]
                bucket["frames"] += 1
                bucket["empty"] += empty
                counts["frames"] += 1
                counts["empty"] += empty
                counts["running_empty"] += empty and not r["stopped"]
                counts["ball_only"] += not people and ball is not None
                counts["players_only"] += bool(people) and ball is None
                counts["both"] += bool(people) and ball is not None
                counts["ten_players"] += len(people) == 10
                counts["ball_missing"] += ball is None
                counts["players"] += len(people)
                counts["negative_ball_z"] += ball is not None and ball["z_m"] < 0
                run = run + 1 if ball and not ball["detected"] else 0
                counts["longest_ball_extrapolated"] = max(
                    run, counts["longest_ball_extrapolated"]
                )
                for obj in people + ([ball] if ball else []):
                    kind = "player" if "id" in obj else "ball"
                    key = kind + ("_detected" if obj["detected"] else "_extrapolated")
                    counts[key] += 1
                    bucket[key] += 1
                    error[key] += obj["error_m"]
                    if kind == "player":
                        observed.add(obj["id"])
                        counts["jersey_disagreements"] += (
                            labels[obj["id"]] != obj["jersey"]
                        )
                    for axis in ("x_m", "y_m", "z_m"):
                        v = obj[axis]
                        limits = ranges.setdefault(kind + "_" + axis, [v, v])
                        limits[0] = min(limits[0], v)
                        limits[1] = max(limits[1], v)
                for name, time, period in links.pop(i, []):
                    counts[name + "_linked"] += 1
                    counts[name + "_clock_mismatch"] += time != ms or q != period
                    counts[name + "_observed_ball"] += bool(ball and ball["detected"])
            writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
    check(previous is not None, "No tracking frames")
    counts.update(
        last_frame=previous["frame"],
        last_ms=previous["wall_ms"],
        distinct_players=len(observed),
        unlinked_anchors=sum(map(len, links.values())),
    )
    counts["parquet_rows"] = pq.ParquetFile(out).metadata.num_rows
    check(
        counts["parquet_rows"]
        == counts["frames"]
        == sum(v["frames"] for v in spans.values())
        == sum(counts[k] for k in ("empty", "ball_only", "players_only", "both"))
        == counts["ball_missing"]
        + counts["ball_detected"]
        + counts["ball_extrapolated"]
        and counts["players"]
        == counts["player_detected"] + counts["player_extrapolated"],
        "Unreconciled observations",
    )
    return {
        "counts": counts,
        "periods": spans,
        "ranges_m": ranges,
        "mean_provider_error_m": {k: v / counts[k] for k, v in error.items()},
    }


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit(root):
    sources = {k: root / ("114243_" + k) for k in SHA}
    for k, path in sources.items():
        check(digest(path) == SHA[k], f"Unexpected source digest for {k}")
    meta = json.loads(sources["game_data.json"].read_bytes())
    events = json.loads(sources["dynamic_events.json"].read_bytes())
    check(meta["gameId"] == 114243, "Wrong game")
    totals = score(meta, events)
    folder = Path(tempfile.mkdtemp(prefix="audit-", dir=root))
    out = folder / "court.parquet"
    report = stream(sources["tracking_data.jsonl.gz"], meta, events, out)
    c = report["counts"]
    check(
        c["start_linked"] + c["end_linked"] + c["ft_linked"] + c["unlinked_anchors"]
        == 2 * len(events["shots"]) + len(events["free_throws"]),
        "Anchor reconciliation failed",
    )
    published = {"home": 83, "away": 68}
    report.update(
        revision=REV,
        sha256=SHA,
        pyarrow=pa.__version__,
        parquet_sha256=digest(out),
        event_rows={k: len(v) for k, v in events.items()},
        scoring=totals,
        published=published,
        difference={k: totals[k]["points"] - published[k] for k in SIDES},
    )
    (folder / "summary.json").write_bytes(
        (json.dumps(report, sort_keys=True, indent=2) + "\n").encode()
    )
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(audit(parser.parse_args().root))
