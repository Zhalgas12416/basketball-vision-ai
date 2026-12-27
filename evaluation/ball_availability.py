"""C.2N offline flag census. No trajectory estimates."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from evaluation.court_audit import REV, check, digest, frames, number

PINS = {
    114234: (
        "2025-10-18T19:00:00Z",
        1331,
        1322,
        31697559,
        "822ba4e3d216f7098bcbb0845596d0dff9ad18f2dd971cbd748293bb4527eadd",
        "988b8a2ca3a8cc9c1c2a2838ab9a2d8d1add64cafd1113f0c63d2439f5164690",
    ),
    191313: (
        "2026-05-29T18:30:00Z",
        1322,
        1331,
        35898393,
        "b3ac6345eb8ae877d58626cce16ed05df08e21139156db1355a2bbbd94121c65",
        "a1c7cc6b5070686a8c5254a4a89627d289680c9f103bbe469b850f24a0742883",
    ),
}


def lengths(values):
    return {
        "count": len(values),
        "samples": sum(values),
        "max": max(values, default=None),
        "median": float(np.median(values)) if values else None,
        "p95": float(np.percentile(values, 95)) if values else None,
    }


def audit(records, meta):
    c = Counter(
        observed=0, extrapolated=0, malformed=0, absent=0, bracketed_extrapolated=0
    )
    invalid = set()

    def screened():
        for r in records:
            b = r["ball"]
            if isinstance(b, dict) and b:
                flag = b.get("isDetected")
                if type(flag) not in (float, int) or flag not in (0, 1):
                    invalid.add(r["frameIdx"])
                    c["negative_z"] += number(b["xyz"][2]) < 0
                    # Isolate malformed flags without assigning them a detection state.
                    r = dict(r, ball={})
            yield r

    runs = {"observed": [], "extrapolated": []}
    previous = state = None
    running = 0
    bracket = False
    for row in frames(screened(), meta):
        ball = row["ball"]
        kind = (
            "malformed"
            if row["frame"] in invalid
            else "absent"
            if ball is None
            else "observed"
            if ball["detected"]
            else "extrapolated"
        )
        c[kind] += 1
        c["frames"] += 1
        c["negative_z"] += ball is not None and ball["z_m"] < 0
        c["players"] += len(row["players"])
        c["players_detected"] += sum(p["detected"] for p in row["players"])
        c["stopped"] += row["stopped"]
        linked = False
        if previous:
            step = row["frame"] - previous["frame"]
            dt = row["wall_ms"] - previous["wall_ms"]
            boundary = row["period"] != previous["period"]
            c["period_changes"] += boundary
            c["missing_indices"] += step - 1
            c["frame_gaps"] += step != 1
            c["time_gaps"] += dt != 40
            c["clock_mismatch"] += dt != 40 * step
            linked = step == 1 and dt == 40 and not boundary
        if kind in runs:
            if kind != state or not linked:
                runs[kind].append(0)
            runs[kind][-1] += 1
        live = linked and not previous["stopped"] and not row["stopped"]
        if kind == "observed" and not row["stopped"]:
            if live and state == "extrapolated" and bracket:
                c["bracketed_extrapolated"] += 1
            running = running + 1 if live and state == "observed" else 1
            c["windows"] += int(running % 7 == 0)
            c["overlapping_starts"] += running >= 7
        else:
            running = 0
        bracket = live and kind == "extrapolated" and (state == "observed" or bracket)
        previous, state = row, kind
    c["present"] = c["observed"] + c["extrapolated"] + c["malformed"]
    c["players_extrapolated"] = c["players"] - c["players_detected"]
    check(
        c["frames"] > 0
        and c["frames"] == c["present"] + c["absent"]
        and all(sum(v) == c[k] for k, v in runs.items()),
        "Unreconciled rows",
    )
    return {
        **c,
        "windows": c["windows"],
        "overlapping_starts": c["overlapping_starts"],
        "eligible": c["observed"] >= 200 and c["windows"] >= 100,
        **{k + "_runs": lengths(v) for k, v in runs.items()},
    }


def game(root, key):
    date, home, away, size, msha, tsha = PINS[key]
    source = root / f"{key}_tracking_data.jsonl.gz"
    metadata = root / f"{key}_game_data.json"
    check(
        source.stat().st_size == size
        and digest(source) == tsha
        and digest(metadata) == msha,
        "Source mismatch",
    )
    meta = json.loads(metadata.read_bytes())
    check(
        (
            meta["gameId"],
            meta["date"],
            meta["homeTeam"]["teamId"],
            meta["awayTeam"]["teamId"],
        )
        == (key, date, home, away),
        "Fixture mismatch",
    )
    with gzip.open(source, "rt", encoding="utf8") as f:
        return audit(map(json.loads, f), meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = {"revision": REV, "games": {key: game(args.root, key) for key in PINS}}
    with args.out.open("xb") as out:
        out.write(json.dumps(report, sort_keys=True, indent=2).encode())
    print(digest(args.out))
