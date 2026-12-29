"""C2AO synthetic contract only. No real input path, model loader or capture."""
import argparse
import ast
from collections import Counter
from datetime import UTC, date, datetime
import hashlib
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np

FREEZE = "bb7a6b057b0fba8e522d1f5202243053d41f3ae9d170ae7a8d2a35bf48eb7dfe"


def source(name, pin):
    text = Path(__file__).with_name(name).read_text(encoding="utf-8-sig")
    if hashlib.sha256(text.encode()).hexdigest() != pin:
        raise ValueError("Frozen file changed: " + name)
    return text


CFG = json.loads(source("c2ao_protocol.json", FREEZE))
ARMS = tuple(CFG["arms"])
CUTOFF = datetime.fromisoformat(CFG["after_utc"])
GRID = tuple((x, y) for y in CFG["y"] for x in CFG["x"])


def pure(name, pin, names, **env):
    # C2Q imports the media/Parquet stack at module level. Reuse only audited
    # pure definitions from immutable local source. Never compile user input.
    tree = ast.parse(source(name, pin))
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in tree.body} != set(names):
        raise ValueError("Missing frozen helper")
    exec(compile(tree, name, "exec"), env)
    return SimpleNamespace(**{k: env[k] for k in names})


p = pure("prospective.py", "8532189ccdcf8e4b3d845ebe184a9a85c7d8edf4bb3536e46a5fcb32a61538d1",
         "require known independent blind number validate_ball balls fraction rates".split(),
         math=math, date=date, Counter=Counter, re=re, B={"center_tolerance_px": CFG["primary"]})
t = pure("time_forward.py", "f8b1426ee0c6d13a2180e799f3f304b0f05bc4f137fc437080f8127347ac4675",
         ["occurrence", "disjoint"], p=p, re=re, datetime=datetime, CUTOFF=CUTOFF,
         urlsplit=urlsplit, ZoneInfo=ZoneInfo, ZoneInfoNotFoundError=ZoneInfoNotFoundError)
require = p.require


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def tiles(frame):
    require(frame.shape == (1080, 1920, 3) and frame.dtype == np.uint8, "Native BGR only")
    for x, y in GRID:
        yield (x, y), frame[y:y+640, x:x+640].transpose(2, 0, 1).astype(np.float32)


def select(outputs):
    """Ordered ((x,y), decoded 8400x6 array) stream for one arm and frame."""
    best = None
    for origin, (offset, raw) in zip(GRID, outputs, strict=True):
        require(origin == offset and raw.shape == (8400, 6) and raw.dtype == np.float32
                and np.isfinite(raw).all(), "Invalid tile or output")
        xy, wh, prob = raw[:, :2], raw[:, 2:4], raw[:, 4:]
        require(((prob >= 0) & (prob <= 1)).all(), "Invalid probabilities")
        valid = ((xy >= 0) & (xy < 640) & (wh > 0) & (wh <= 640)).all(1)
        scores = np.where(valid, prob[:, 0] * prob[:, 1], -1)
        j = int(scores.argmax())
        score = float(scores[j])
        if score >= float(np.float32(CFG["confidence"])) and (best is None or score > best[2]):
            best = [float(xy[j, k]) + origin[k] for k in (0, 1)] + [score]
    return best


def validate(plan, labels, now):
    games = plan["games"]
    require(plan["freeze"] == FREEZE and len(games) >= CFG["games"], "Freeze or game count")
    p.known(plan["reviewer"])
    require(digest(plan["history"]) == HISTORY_PIN, "Synthetic registry mismatch")
    t.disjoint(plan["history"], games)
    records = []
    totals = Counter()
    for g, lab in zip(games, labels, strict=True):
        require(g["game_id"].startswith("synthetic-"), "Real data disabled")
        t.occurrence(g, now)
        stamp = g["recording_start"]
        require(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", stamp)
                and CUTOFF < datetime.fromisoformat(stamp) <= datetime.fromisoformat(g["occurrence"]["actual_start"]),
                "Recording must begin after freeze and cover tipoff")
        require(g["lineage_verified"] is True, "Unresolved lineage")
        p.known(g["lineage_evidence"])
        p.blind(lab)
        require(lab["mode"] == "blind" and lab["selection_sha256"] == digest(plan),
                "Invalid selection or label provenance")
        for key in ("game_id", "sha256", "width", "height", "time_base"):
            require(lab[key] == g[key], "Source metadata mismatch")
        require((g["width"], g["height"]) == (1920, 1080) and len(g["time_base"]) == 2
                and all(type(n) is int and n > 0 for n in g["time_base"]), "Video geometry or clock")
        last = None
        require(g["frames"], "Empty selection")
        for f, row in zip(g["frames"], lab["labels"], strict=True):
            i, pts = f["frame"], f["source_pts"]
            require(type(i) is int and type(pts) is int and 0 <= i < g["frame_count"]
                    and (last is None or (i > last[0] and pts > last[1])), "Frame sequence")
            last = i, pts
            require(re.fullmatch("[0-9a-f]{64}", f["pixel_sha256"])
                    and set(row) == {"frame", "source_pts", "state", "u", "v"}
                    and type(row["frame"]) is type(row["source_pts"]) is int
                    and (row["frame"], row["source_pts"]) == last, "Frame/PTS mismatch")
            p.validate_ball(row)
            totals[row["state"]] += 1
            records.append((g["game_id"], f, row))
    require(totals["visible"] + totals["partial"] >= CFG["positives"]
            and totals["absent"] >= CFG["absences"], "Insufficient labels")
    return records


def metrics(c):
    out = p.rates(c)
    out.pop("fallback_calls", None)
    for state in ("visible", "partial"):
        out[state+"_recall"] = p.fraction(c[state+"_hits"], c[state])
    return out


def score(plan, labels, cache, pins, now):
    require(pins == [digest(x) for x in (plan, labels, cache)], "Artifact digest mismatch")
    records = validate(plan, labels, now)
    require(cache["freeze"] == FREEZE and cache["selection"] == pins[0]
            and cache["arms"] == CFG["arms"], "Cache provenance")
    groups = {g["game_id"]: [Counter(), Counter(), Counter()] for g in plan["games"]}
    pooled = [Counter(), Counter(), Counter()]
    for (gid, f, lab), row in zip(records, cache["rows"], strict=True):
        require(row["game_id"] == gid and digest(row["frame"]) == digest(f)
                and set(row["outputs"]) == set(ARMS), "Wrong frame or arm")
        counts = []
        for arm in ARMS:
            pred = row["outputs"][arm]
            if pred is not None:
                require(isinstance(pred, list) and len(pred) == 3 and all(map(p.number, pred))
                        and 0 <= pred[0] < 1920 and 0 <= pred[1] < 1080
                        and float(np.float32(CFG["confidence"])) <= pred[2] <= 1, "Invalid prediction")
            counts.append(p.balls(lab, pred))
        a, b = (c["tp"] for c in counts)
        counts.append(Counter(recovered=int(b > a), lost=int(a > b), shared=a*b))
        for dest in (groups[gid], pooled):
            for c, delta in zip(dest, counts, strict=True):
                c.update(delta)

    def summarize(group):
        return {ARMS[0]: metrics(group[0]), ARMS[1]: metrics(group[1]),
                "AL_vs_AJ_16px": dict(group[2])}

    result = summarize(pooled)
    for arm in ARMS:
        m = result[arm]
        m["numeric_gate"] = (m["precision"] is not None and m["precision"] >= CFG["min_precision"]
                             and m["recall"] >= CFG["min_recall"] and m["absent_fpr"] <= CFG["max_alarm"])
    return {"scope": "SYNTHETIC ONLY - no model measured", "pooled": result,
            "games": {k: summarize(v) for k, v in groups.items()}}

# Fabricated identifiers for contract tests. No historical files or game manifests read.
HISTORY = [{"game_id": "synthetic-old", "recording_id": "old-copy", "origin": "example:old",
            "sha256": "a"*64, "fixture": "2025-01-01|red|blue"}]
HISTORY_PIN = digest(HISTORY)
NOW = datetime(2031, 1, 1, tzinfo=UTC)


def fixture():
    games, labels, rows = [], [], []
    for n in range(3):
        gid = f"synthetic-{n}"
        day = f"2030-01-0{n+1}"
        meta = dict(game_id=gid, sha256=digest(gid), width=1920, height=1080, time_base=[1, 30])
        evidence = dict(verified=True, status="final", time_basis="actual_tipoff", reviewer="synthetic",
                        actual_start_evidence="fixture clock", recording_evidence="fixture record",
                        rights_evidence="generated", timezone="UTC", final_score=[1, 2],
                        official_result=f"https://example.invalid/{gid}", actual_start=day+"T12:00:00Z")
        games.append(dict(**meta, fixture=day+"|green|gold", recording_id="rec-"+gid,
                          origin="example:"+gid, full_game=True, occurrence=evidence,
                          recording_start=day+"T11:59:00Z", lineage_verified=True,
                          lineage_evidence="synthetic only", frame_count=1000, frames=[]))
        labels.append(dict(**meta, method="manual", blind=True, mode="blind",
                           annotator="simulated", model_assisted=False, labels=[]))
        for i in range(108):
            frame = dict(frame=i*3, source_pts=10+i*3)
            item = dict(**frame, pixel_sha256=digest([gid, i]))
            games[-1]["frames"].append(item)
            state = ("visible" if i < 60 else "partial" if i < 70 else "absent" if i < 105
                     else "occluded" if i == 105 else "unresolved")
            point = 100 if i < 70 else None
            labels[-1]["labels"].append(dict(**frame, state=state, u=point, v=point))
            aj = [100, 100, .9] if i < 50 else None
            al = [116, 100, .8] if 10 <= i < 70 else None
            rows.append(dict(game_id=gid, frame=item, outputs=dict(zip(ARMS, (aj, al)))))
    plan = dict(freeze=FREEZE, reviewer="synthetic", history=HISTORY, games=games)
    for lab in labels:
        lab["selection_sha256"] = digest(plan)
    cache = dict(freeze=FREEZE, selection=digest(plan), arms=dict(CFG["arms"]), rows=rows)
    return plan, labels, cache


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("synthetic", "collect"))
    args = parser.parse_args(argv)
    if args.action != "synthetic":
        parser.error("Real collection disabled. Separate approval and a new collector are required.")
    # Drive the same selection path with one fabricated border detection.
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[-1, -1, 0] = 1

    def fake_outputs():
        for origin, tile in tiles(frame):
            raw = np.zeros((8400, 6), dtype=np.float32)
            if tile[0, -1, -1]:
                raw[0] = (639, 639, 4, 4, 1, .75)
            yield origin, raw

    require(select(fake_outputs()) == [1919, 1079, .75], "Border transform failed")
    items = fixture()
    print(json.dumps(score(*items, [digest(x) for x in items], NOW), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
